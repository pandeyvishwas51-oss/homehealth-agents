"""Optional LLM wording on top of deterministic planning.

Planning never needs a key. Summaries and draft messages try LiteLLM when
a key is present and fall back to templates otherwise. A model refusal
(finish_reason content_filter or refusal, or a refusal field) also falls
back. The ops team still has to confirm every shift and every message.
"""

from __future__ import annotations

import os
from pathlib import Path

from workforce.audit import default_audit_path, record_recommendation
from workforce.models import (
    ActionKind,
    CoverageStatus,
    DraftMessage,
    MessageKind,
    SuggestedAction,
    WorkforceIntake,
    WorkforcePlan,
)
from workforce.planning import PlanningResult, plan_workforce

DEFAULT_XAI_MODEL = "xai/grok-4.6"
REFUSAL_REASONS = frozenset({"content_filter", "refusal"})


def _env_key(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _any_api_key() -> bool:
    return any(
        _env_key(name)
        for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    )


def detect_model(explicit: str | None = None) -> str | None:
    """Pick a LiteLLM model id, or None if wording should stay template-based."""
    if not _any_api_key():
        return None
    if explicit:
        return explicit
    env_model = _env_key("WORKFORCE_MODEL")
    if env_model:
        return env_model
    if _env_key("XAI_API_KEY"):
        return DEFAULT_XAI_MODEL
    if _env_key("OPENAI_API_KEY"):
        return "gpt-4o-mini"
    return "anthropic/claude-3-5-sonnet-latest"


def _call_llm(model: str, messages: list[dict[str, str]]):
    """Thin wrapper so tests can mock the network without importing LiteLLM."""
    os.environ.setdefault("LITELLM_TELEMETRY", "False")
    from litellm import completion

    return completion(model=model, messages=messages, max_tokens=500, temperature=0.2)


def _pick(obj, name: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _coerce_content(content) -> str | None:
    if content is None:
        return None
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
    elif isinstance(content, dict):
        inner = content.get("text") or content.get("content")
        content = inner if inner is None or isinstance(inner, str) else str(inner)
    elif not isinstance(content, str):
        content = str(content)
    if content is not None:
        content = str(content).strip() or None
    return content


def _message_content(response) -> tuple[str | None, str, str | None]:
    """Return (text, finish_reason, refusal_text)."""
    try:
        if isinstance(response, dict):
            choices = response.get("choices") or []
        else:
            choices = _pick(response, "choices") or []
        if not isinstance(choices, (list, tuple)) or not choices:
            return None, "empty", None
        choice = choices[0]
        if choice is None:
            return None, "empty", None
        finish_reason = _pick(choice, "finish_reason") or "stop"
        if hasattr(finish_reason, "value"):
            finish_reason = finish_reason.value
        message = _pick(choice, "message")
        if message is None:
            return None, str(finish_reason), None
        refusal = _pick(message, "refusal")
        content = _coerce_content(_pick(message, "content"))
        if refusal is not None:
            refusal = str(refusal).strip() or None
        return content, str(finish_reason), refusal
    except Exception:
        return None, "error", None


def _counts(result: PlanningResult) -> tuple[int, int, int]:
    under = sum(
        1 for gap in result.coverage if gap.status is CoverageStatus.UNDERSTAFFED
    )
    slack = sum(
        1 for gap in result.coverage if gap.status is CoverageStatus.OVERSTAFFED
    )
    covered = sum(
        1 for gap in result.coverage if gap.status is CoverageStatus.COVERED
    )
    return under, slack, covered


def rule_based_summary(result: PlanningResult) -> str:
    under, slack, covered = _counts(result)
    bits: list[str] = [
        f"Staffing plan as of {result.config.as_of.isoformat()}.",
        f"Coverage: {under} understaffed, {slack} overstaffed, {covered} covered.",
    ]
    if under:
        worst = max(
            (gap for gap in result.coverage if gap.status is CoverageStatus.UNDERSTAFFED),
            key=lambda gap: gap.gap_hours,
        )
        bits.append(
            f"Largest gap is {worst.area} {worst.date.isoformat()} "
            f"{worst.block.value}: {worst.gap_hours:.1f} hours short."
        )
    if result.compliance:
        names = ", ".join(
            f"{flag.provider_name} ({flag.credential_kind} {flag.status.value})"
            for flag in result.compliance[:4]
        )
        bits.append(f"Credential flags: {names}.")
    if result.wellbeing:
        names = ", ".join(
            f"{flag.provider_name} {flag.kind.value}"
            for flag in result.wellbeing[:5]
        )
        bits.append(f"Wellbeing flags: {names}.")
    if not result.compliance and not result.wellbeing and under == 0:
        bits.append("No credential or wellbeing flags. Demand is covered.")
    bits.append(
        "Decision support only. An ops coordinator must confirm every shift "
        "and every message. This plan does not commit a roster or contact anyone."
    )
    return " ".join(bits)


def _largest_gap(result: PlanningResult):
    under = [
        gap for gap in result.coverage if gap.status is CoverageStatus.UNDERSTAFFED
    ]
    if not under:
        return None
    return max(under, key=lambda gap: gap.gap_hours)


def _shift_offer_target(result: PlanningResult) -> SuggestedAction | None:
    offers = [
        action
        for action in result.suggested_actions
        if action.kind is ActionKind.OFFER_HOURS
    ]
    if offers:
        return offers[0]
    fills = [
        action
        for action in result.suggested_actions
        if action.kind is ActionKind.FILL_GAP
    ]
    return fills[0] if fills else None


def _credential_target(result: PlanningResult):
    if not result.compliance:
        return None
    return result.compliance[0]


def _provider_name(result: PlanningResult, provider_id: str | None) -> str:
    if not provider_id:
        return "a provider"
    for provider in result.providers:
        if provider.id == provider_id:
            return provider.name
    return provider_id


def rule_based_shift_offer(result: PlanningResult) -> DraftMessage | None:
    action = _shift_offer_target(result)
    if action is None:
        return None
    gap = _largest_gap(result)
    name = _provider_name(result, action.provider_id)
    provider_id = action.provider_id or "unassigned"
    if gap is not None:
        body = (
            f"Hi {name}. Ops is reviewing a draft shift offer for {gap.area} "
            f"on {gap.date.isoformat()} {gap.block.value}. That block is "
            f"{gap.gap_hours:.1f} hours short. This draft is not a booking "
            f"and must not be sent until an ops coordinator confirms."
        )
    else:
        body = (
            f"Hi {name}. Ops is reviewing a draft offer of extra hours. "
            f"{action.summary} This draft is not a booking and must not be "
            f"sent until an ops coordinator confirms."
        )
    return DraftMessage(
        kind=MessageKind.SHIFT_OFFER,
        provider_id=provider_id,
        provider_name=name,
        body=body,
        source="rules",
        model=None,
        needs_ops_confirm=True,
    )


def rule_based_credential_reminder(result: PlanningResult) -> DraftMessage | None:
    flag = _credential_target(result)
    if flag is None:
        return None
    if flag.status.value == "expired":
        timing = f"expired on {flag.expires_on.isoformat()}"
    else:
        timing = (
            f"expires on {flag.expires_on.isoformat()} "
            f"({flag.days_until_expiry} days)"
        )
    beyond = ""
    if flag.scheduled_beyond_expiry:
        beyond = " A shift was recorded after that date. Do not add more."
    body = (
        f"Hi {flag.provider_name}. Your {flag.credential_kind} {timing}. "
        f"Please start renewal with the licensing board.{beyond} "
        f"This reminder is a draft. Ops must confirm before it is sent."
    )
    return DraftMessage(
        kind=MessageKind.CREDENTIAL_REMINDER,
        provider_id=flag.provider_id,
        provider_name=flag.provider_name,
        body=body,
        source="rules",
        model=None,
        needs_ops_confirm=True,
    )


def template_messages(result: PlanningResult) -> list[DraftMessage]:
    messages: list[DraftMessage] = []
    reminder = rule_based_credential_reminder(result)
    offer = rule_based_shift_offer(result)
    if reminder is not None:
        messages.append(reminder)
    if offer is not None:
        messages.append(offer)
    return messages


def parse_bundle(text: str) -> tuple[str, str | None]:
    marker = "DRAFT MESSAGE:"
    if marker in text:
        summary, _, rest = text.partition(marker)
        summary = summary.replace("SUMMARY:", "").strip()
        return summary, rest.strip() or None
    return text.replace("SUMMARY:", "").strip(), None


def _prompt(result: PlanningResult) -> list[dict[str, str]]:
    system = (
        "You write short staffing notes for a home healthcare ops team. "
        "4 to 8 sentences. Plain language. This is decision support: the "
        "ops team must confirm before any shift is booked or any message "
        "is sent. Do not claim the roster is committed. Do not give clinical "
        "advice. Cover the largest coverage gap, credential flags, and "
        "burnout or retention flags. After the summary, if a draft message "
        "is warranted, add a line DRAFT MESSAGE: followed by one short "
        "provider message (shift offer or credential reminder) marked as a draft."
    )
    under, slack, covered = _counts(result)
    coverage_lines = [
        f"{gap.area} {gap.date.isoformat()} {gap.block.value} "
        f"{gap.status.value} gap={gap.gap_hours}"
        for gap in result.coverage[:12]
    ]
    compliance_lines = [flag.reason for flag in result.compliance]
    wellbeing_lines = [flag.reason for flag in result.wellbeing]
    action_lines = [f"{action.kind.value}: {action.summary}" for action in result.suggested_actions[:8]]
    user = (
        f"as_of={result.config.as_of.isoformat()}\n"
        f"coverage_counts under={under} slack={slack} covered={covered}\n"
        f"Coverage:\n" + "\n".join(coverage_lines or ["none"]) + "\n"
        f"Compliance:\n" + "\n".join(compliance_lines or ["none"]) + "\n"
        f"Wellbeing:\n" + "\n".join(wellbeing_lines or ["none"]) + "\n"
        f"Actions:\n" + "\n".join(action_lines or ["none"])
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def explain_and_draft(
    result: PlanningResult,
    *,
    use_llm: bool = True,
    model: str | None = None,
) -> tuple[str, list[DraftMessage], str, str | None]:
    """Return (summary, messages, source, model_id). source is llm, rules, or refused."""
    fallback_summary = rule_based_summary(result)
    fallback_messages = template_messages(result)
    chosen_model = detect_model(model) if use_llm else None
    if not chosen_model:
        return fallback_summary, fallback_messages, "rules", None
    try:
        response = _call_llm(chosen_model, _prompt(result))
        text, finish_reason, refusal = _message_content(response)
    except Exception:
        return fallback_summary, fallback_messages, "rules", chosen_model
    if finish_reason in REFUSAL_REASONS or refusal:
        return fallback_summary, fallback_messages, "refused", chosen_model
    if not text:
        return fallback_summary, fallback_messages, "rules", chosen_model
    summary, drafted = parse_bundle(text)
    if not summary:
        return fallback_summary, fallback_messages, "rules", chosen_model
    messages = fallback_messages
    if drafted and messages:
        first = messages[0]
        messages = [
            DraftMessage(
                kind=first.kind,
                provider_id=first.provider_id,
                provider_name=first.provider_name,
                body=drafted,
                source="llm",
                model=chosen_model,
                needs_ops_confirm=True,
            ),
            *messages[1:],
        ]
    return summary, messages, "llm", chosen_model


def run(
    intake: WorkforceIntake,
    *,
    use_llm: bool = True,
    model: str | None = None,
    audit_path: Path | None = None,
) -> WorkforcePlan:
    result = plan_workforce(
        intake.providers,
        intake.forecast,
        intake.planning_config(),
        intake.proposed_shifts,
    )
    summary, messages, source, used_model = explain_and_draft(
        result, use_llm=use_llm, model=model
    )
    from datetime import datetime, timezone

    plan = WorkforcePlan(
        generated_at=datetime.now(timezone.utc),
        as_of=intake.as_of,
        coverage=result.coverage,
        compliance=result.compliance,
        wellbeing=result.wellbeing,
        suggested_actions=result.suggested_actions,
        draft_messages=messages,
        summary=summary,
        explanation_source=source,
        model=used_model,
        needs_ops_confirmation=True,
    )
    record_recommendation(
        intake=intake,
        plan=plan,
        path=audit_path or default_audit_path(),
    )
    return plan
