"""Optional LLM wording on top of deterministic matching.

Matching never needs a key. Explanations try LiteLLM when a key is
present and fall back to a rule-based paragraph otherwise. A model
refusal (finish_reason content_filter or refusal, or a refusal field)
also falls back. The ops team still has to confirm the assignment.
"""

from __future__ import annotations

import os
from pathlib import Path

from dispatch.audit import default_audit_path, record_recommendation
from dispatch.matching import MatchResult, match_request
from dispatch.models import DispatchPlan, Provider, VisitRequest

DEFAULT_XAI_MODEL = "xai/grok-4.6"
REFUSAL_REASONS = frozenset({"content_filter", "refusal"})


def _any_api_key() -> bool:
    return any(
        (os.environ.get(name) or "").strip()
        for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    )


def detect_model(explicit: str | None = None) -> str | None:
    """Pick a LiteLLM model id, or None if explanations should stay rule-based."""
    if not _any_api_key():
        return None
    if explicit:
        explicit = explicit.strip()
        if explicit:
            return explicit
    env_model = (os.environ.get("DISPATCH_MODEL") or "").strip()
    if env_model:
        return env_model
    if os.environ.get("XAI_API_KEY"):
        return DEFAULT_XAI_MODEL
    if os.environ.get("OPENAI_API_KEY"):
        return "gpt-4o-mini"
    return "anthropic/claude-3-5-sonnet-latest"


def _call_llm(model: str, messages: list[dict[str, str]]):
    """Thin wrapper so tests can mock the network without importing LiteLLM."""
    os.environ.setdefault("LITELLM_TELEMETRY", "False")
    from litellm import completion

    return completion(model=model, messages=messages, max_tokens=400, temperature=0.2)


def _message_content(response) -> tuple[str | None, str, str | None]:
    """Return (text, finish_reason, refusal_text)."""
    if response is None:
        return None, "empty", None
    choices = getattr(response, "choices", None)
    if isinstance(response, dict):
        choices = response.get("choices", choices)
    if not choices or isinstance(choices, (str, bytes, dict)):
        return None, "empty", None
    try:
        choice = choices[0]
    except (TypeError, KeyError, IndexError):
        return None, "malformed", None
    if choice is None:
        return None, "malformed", None
    if isinstance(choice, dict):
        finish_reason = choice.get("finish_reason") or "stop"
        message = choice.get("message")
    else:
        finish_reason = getattr(choice, "finish_reason", None) or "stop"
        message = getattr(choice, "message", None)
    if message is None:
        return None, str(finish_reason), None
    if isinstance(message, dict):
        refusal = message.get("refusal")
        content = message.get("content")
    else:
        refusal = getattr(message, "refusal", None)
        content = getattr(message, "content", None)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        content = "".join(parts) if parts else None
    if content is not None:
        content = str(content).strip() or None
    if refusal is not None:
        refusal = str(refusal).strip() or None
    return content, str(finish_reason), refusal


def rule_based_explanation(request: VisitRequest, match: MatchResult) -> str:
    bits: list[str] = []
    services = ", ".join(request.services)
    window = (
        f"{request.window.start.strftime('%Y-%m-%d %H:%M')} to "
        f"{request.window.end.strftime('%H:%M')}"
    )
    bits.append(
        f"Visit {request.id} needs {services} for {request.patient_label} "
        f"in area {request.area} ({window}, {request.priority.value}, "
        f"{request.duration_minutes} min)."
    )
    top = match.recommended
    if top is None:
        bits.append(
            "No eligible provider or team covers the skills, credentials, "
            "and time window. Do not assign from this list."
        )
    elif len(top.members) == 1:
        member = top.members[0]
        bits.append(
            f"Recommend {member.provider_name} ({member.provider_id}) as a "
            f"solo visit, score {top.score:.4f}. They are {member.distance_km:.1f} km "
            f"from the patient area, overlap {member.overlap_minutes} min, "
            f"current load {member.current_load}."
        )
    else:
        names = " and ".join(member.provider_name for member in top.members)
        roles = "; ".join(
            f"{member.provider_name} on {', '.join(member.assigned_services)}"
            for member in top.members
        )
        bits.append(
            f"Recommend a {len(top.members)}-person team ({names}), "
            f"score {top.score:.4f}. Roles: {roles}. Shared free time "
            f"{top.common_overlap_minutes} min. Sending two people costs a "
            f"coordination penalty versus a crosstrained solo."
        )
    if match.close_call and match.close_call_with:
        bits.append(
            f"Close call with {match.close_call_with}. Scores are within "
            f"the {0.08:.2f} band; ops should glance at both."
        )
    notable = [
        flag
        for flag in match.conflicts
        if flag.code in {"lapsed_credential", "double_booked", "window_mismatch"}
    ]
    if notable:
        bits.append(
            "Conflicts that changed the list: "
            + "; ".join(flag.message for flag in notable[:4])
            + "."
        )
    if request.special_instructions:
        bits.append(f"Special instructions: {request.special_instructions}")
    bits.append(
        "Decision support only. An ops coordinator must confirm before "
        "anyone is sent. This plan does not write a booking."
    )
    return " ".join(bits)


def _prompt(request: VisitRequest, match: MatchResult) -> list[dict[str, str]]:
    system = (
        "You write short dispatch notes for a home healthcare ops team. "
        "4 to 8 sentences. Plain language. This is decision support: the "
        "ops team must confirm before anyone is assigned. Do not claim the "
        "visit is booked. Do not give clinical advice. If special "
        "instructions exist, quote them. If this is a close call, say why "
        "the top pick wins. Mention conflict flags that changed who we send."
    )
    top = match.recommended
    recommended_block = "none"
    if top is not None:
        recommended_block = (
            f"score {top.score:.4f}; shared overlap {top.common_overlap_minutes} min; "
            + "; ".join(
                f"{m.provider_name} ({m.provider_id}) services={m.assigned_services} "
                f"km={m.distance_km} load={m.current_load} score={m.score:.4f}"
                for m in top.members
            )
        )
    alt_lines = []
    for candidate in match.candidates[:6]:
        status = "eligible" if candidate.eligible else "rejected"
        alt_lines.append(
            f"{candidate.provider_name} score={candidate.score:.4f} {status} "
            f"reasons={candidate.reject_reasons}"
        )
    user = (
        f"Visit {request.id}: services={request.services} area={request.area} "
        f"window={request.window.start.isoformat()} to {request.window.end.isoformat()} "
        f"priority={request.priority.value} duration_min={request.duration_minutes}\n"
        f"Patient label: {request.patient_label}\n"
        f"Special instructions: {request.special_instructions or 'none'}\n"
        f"Recommended: {recommended_block}\n"
        f"Close call: {match.close_call} next={match.close_call_with}\n"
        f"Conflicts: {[flag.model_dump() for flag in match.conflicts]}\n"
        f"Top candidates:\n" + "\n".join(alt_lines)
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def explain(
    request: VisitRequest,
    match: MatchResult,
    *,
    use_llm: bool = True,
    model: str | None = None,
) -> tuple[str, str, str | None]:
    """Return (text, source, model_id). source is llm, rules, or refused."""
    fallback = rule_based_explanation(request, match)
    chosen_model = detect_model(model) if use_llm else None
    if not chosen_model:
        return fallback, "rules", None
    try:
        response = _call_llm(chosen_model, _prompt(request, match))
    except Exception:
        return fallback, "rules", chosen_model
    text, finish_reason, refusal = _message_content(response)
    if finish_reason in REFUSAL_REASONS or refusal:
        return fallback, "refused", chosen_model
    if not text:
        return fallback, "rules", chosen_model
    return text, "llm", chosen_model


def run(
    request: VisitRequest,
    providers: list[Provider],
    *,
    use_llm: bool = True,
    model: str | None = None,
    audit_path: Path | None = None,
) -> DispatchPlan:
    match = match_request(request, providers)
    text, source, used_model = explain(
        request, match, use_llm=use_llm, model=model
    )
    recommended = match.recommended.members if match.recommended else []
    recommended_score = match.recommended.score if match.recommended else 0.0
    recommended_ids = {member.provider_id for member in recommended}
    alternatives = [
        candidate
        for candidate in match.candidates
        if candidate.provider_id not in recommended_ids
    ][:5]
    plan = DispatchPlan(
        request_id=request.id,
        recommended=recommended,
        recommended_score=recommended_score,
        alternatives=alternatives,
        explanation=text,
        special_instructions=request.special_instructions,
        conflicts=match.conflicts,
        close_call=match.close_call,
        close_call_with=match.close_call_with,
        explanation_source=source,
        model=used_model,
        needs_ops_confirmation=True,
    )
    record_recommendation(
        request=request,
        providers=providers,
        plan=plan,
        path=audit_path or default_audit_path(),
    )
    return plan
