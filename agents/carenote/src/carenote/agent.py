"""Optional LLM wording on top of deterministic structure.

Structuring never needs a key. Summaries, follow-up, and the check-in
try LiteLLM when a key is present and fall back to templates otherwise.
A model refusal (finish_reason content_filter or refusal, or a refusal
field) also falls back. A clinician still has to review and sign.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from carenote.audit import default_audit_path, record_draft
from carenote.models import FollowUp, Visit, VisitRecord, service_label
from carenote.structure import StructuredVisit, structure_visit

DEFAULT_XAI_MODEL = "xai/grok-4.6"
REFUSAL_REASONS = frozenset({"content_filter", "refusal"})
UNSIGNED_REASON = "unsigned pending clinician review; nothing sent"

_FORBIDDEN_CLINICAL = (
    "diagnos",
    "you have",
    "prescribe",
    "increase your dose",
    "stop taking",
    "new prescription",
    "change the prescription",
    "i prescribe",
)


@dataclass
class DraftParts:
    what_was_done: str
    observations: str
    follow_up: FollowUp
    check_in_draft: str
    source: str
    model: str | None
    reason: str


def _any_api_key() -> bool:
    return any(
        os.environ.get(name)
        for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    )


def detect_model(explicit: str | None = None) -> str | None:
    """Pick a LiteLLM model id, or None if drafts should stay template-based."""
    if not _any_api_key():
        return None
    if explicit:
        return explicit
    env_model = os.environ.get("CARENOTE_MODEL")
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

    return completion(model=model, messages=messages, max_tokens=700, temperature=0.2)


def _message_content(response) -> tuple[str | None, str, str | None]:
    """Return (text, finish_reason, refusal_text)."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None, "empty", None
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None) or "stop"
    message = getattr(choice, "message", None)
    if message is None:
        return None, finish_reason, None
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


def extract_json_object(text: str) -> dict | None:
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        data = json.loads(stripped)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def contains_forbidden_clinical(text: str) -> bool:
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    lowered = text.lower()
    return any(token in lowered for token in _FORBIDDEN_CLINICAL)


def flag_follow_up_items(structured: StructuredVisit) -> list[str]:
    items: list[str] = []
    for flag in structured.flags:
        if flag.code == "missing_required":
            items.append(f"Fill required field before sign-off: {flag.field}.")
        elif flag.code == "out_of_range":
            items.append(
                f"Review {flag.field} ({flag.value}); outside expected band "
                f"{flag.expected}. Not a diagnosis."
            )
        else:
            items.append(flag.message)
    hint = structured.visit.follow_up_hint
    if hint and hint.strip():
        items.append(f"Provider follow-up hint: {hint.strip()}")
    return items


def template_check_in(visit: Visit) -> str:
    label = service_label(visit.service)
    return (
        f"Hello, this is a check-in from Meadowview Home Care after today's home visit "
        f"({label}) for {visit.patient_ref}. Please reply if anything feels "
        "different from usual, or if you have a question for the care team. "
        "This message is a draft until a clinician reviews it. For emergencies, "
        "use your local emergency number."
    )


def _article(label: str) -> str:
    return "an" if label[:1].lower() in "aeiou" else "a"


def template_what_was_done(structured: StructuredVisit) -> str:
    visit = structured.visit
    label = service_label(visit.service)
    when = (
        visit.visit_at.strftime("%Y-%m-%d %H:%M")
        if visit.visit_at is not None
        else "unspecified time"
    )
    bits = [
        f"{visit.provider_role} completed {_article(label)} {label} visit for "
        f"{visit.patient_ref} at {when}."
    ]
    vitals_line = structured.vitals.format_line()
    if vitals_line != "not recorded":
        bits.append(f"Vitals recorded: {vitals_line}.")
    if structured.filled_from_notes:
        bits.append(
            "Some vitals were parsed from the visit notes: "
            + ", ".join(structured.filled_from_notes)
            + "."
        )
    if visit.medications:
        meds = "; ".join(med.format_line() for med in visit.medications)
        bits.append(f"Medications recorded as given: {meds}.")
    if visit.wound_site:
        bits.append(f"Wound site recorded: {visit.wound_site}.")
    if visit.specimens:
        bits.append("Specimens recorded: " + ", ".join(visit.specimens) + ".")
    bits.append(
        "This is a draft. A licensed clinician must review and sign "
        "before it is a record. No diagnosis is stated here."
    )
    return " ".join(bits)


def template_observations(visit: Visit) -> str:
    return (
        "Provider notes (unsigned, for clinician review): "
        + visit.notes.strip()
    )


def template_draft(structured: StructuredVisit) -> DraftParts:
    items = flag_follow_up_items(structured)
    follow = FollowUp(needed=bool(items), items=items, source="template")
    return DraftParts(
        what_was_done=template_what_was_done(structured),
        observations=template_observations(structured.visit),
        follow_up=follow,
        check_in_draft=template_check_in(structured.visit),
        source="template",
        model=None,
        reason=f"template: no model used; {UNSIGNED_REASON}",
    )


def _prompt(structured: StructuredVisit) -> list[dict[str, str]]:
    visit = structured.visit
    system = (
        "You draft home healthcare visit documentation for a licensed "
        "clinician to review. Output JSON only with keys what_was_done, "
        "observations, follow_up_items, check_in_message. "
        "Do not state a diagnosis. Do not change or suggest a prescription. "
        "Do not claim the record is signed or that a message was sent. "
        "what_was_done: 2 to 5 sentences on what the provider did. "
        "observations: restate notable notes without interpreting them as a "
        "diagnosis. follow_up_items: a JSON list of short tasks for the "
        "clinician (missing fields, out-of-range vitals to review). "
        "check_in_message: 2 to 4 short sentences to the patient or caregiver "
        "in plain language, no medical claims, no emergency advice beyond "
        "directing true emergencies to local emergency services. "
        "This is decision support. A clinician must sign the record."
    )
    flags = [flag.model_dump() for flag in structured.flags]
    user = (
        f"Visit {visit.id}: service={visit.service} role={visit.provider_role} "
        f"patient={visit.patient_ref} when={visit.visit_at}\n"
        f"Vitals: {structured.vitals.model_dump()}\n"
        f"Medications: {[med.model_dump() for med in visit.medications]}\n"
        f"Wound site: {visit.wound_site or 'none'}\n"
        f"Specimens: {visit.specimens or 'none'}\n"
        f"Follow-up hint: {visit.follow_up_hint or 'none'}\n"
        f"Filled from notes: {structured.filled_from_notes}\n"
        f"Review flags: {flags}\n"
        f"Rough notes:\n{visit.notes}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _merge_follow_up(
    structured: StructuredVisit, llm_items: list[str], source: str
) -> FollowUp:
    seen: set[str] = set()
    merged: list[str] = []
    extra = llm_items if isinstance(llm_items, list) else []
    for item in flag_follow_up_items(structured) + extra:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        merged.append(text)
    return FollowUp(needed=bool(merged), items=merged, source=source)


def _parts_from_llm(
    structured: StructuredVisit, payload: dict, model: str
) -> DraftParts | None:
    what = payload.get("what_was_done")
    observations = payload.get("observations")
    check_in = payload.get("check_in_message")
    raw_items = payload.get("follow_up_items") or []
    if not isinstance(what, str) or not what.strip():
        return None
    if not isinstance(observations, str) or not observations.strip():
        return None
    if not isinstance(check_in, str) or not check_in.strip():
        return None
    if contains_forbidden_clinical(what + " " + observations + " " + check_in):
        return None
    items: list[str] = []
    if isinstance(raw_items, list):
        for item in raw_items:
            if isinstance(item, str) and item.strip():
                items.append(item.strip())
    follow = _merge_follow_up(structured, items, source="llm")
    return DraftParts(
        what_was_done=what.strip(),
        observations=observations.strip(),
        follow_up=follow,
        check_in_draft=check_in.strip(),
        source="llm",
        model=model,
        reason=f"llm draft; {UNSIGNED_REASON}",
    )


def draft(
    structured: StructuredVisit,
    *,
    use_llm: bool = True,
    model: str | None = None,
) -> DraftParts:
    if not isinstance(structured, StructuredVisit):
        raise TypeError("structured must be a StructuredVisit instance")
    fallback = template_draft(structured)
    chosen_model = detect_model(model) if use_llm else None
    if not chosen_model:
        return fallback
    try:
        response = _call_llm(chosen_model, _prompt(structured))
    except Exception:
        fallback.model = chosen_model
        fallback.reason = f"template: model call failed; {UNSIGNED_REASON}"
        return fallback
    text, finish_reason, refusal = _message_content(response)
    if finish_reason in REFUSAL_REASONS or refusal:
        fallback.source = "refused"
        fallback.follow_up.source = "refused"
        fallback.model = chosen_model
        fallback.reason = f"refused ({finish_reason}); template used; {UNSIGNED_REASON}"
        return fallback
    if not text:
        fallback.model = chosen_model
        fallback.reason = f"template: empty model output; {UNSIGNED_REASON}"
        return fallback
    payload = extract_json_object(text)
    if not payload:
        fallback.model = chosen_model
        fallback.reason = f"template: model output was not JSON; {UNSIGNED_REASON}"
        return fallback
    parts = _parts_from_llm(structured, payload, chosen_model)
    if parts is None:
        fallback.model = chosen_model
        fallback.reason = (
            f"template: model draft failed safety or schema checks; {UNSIGNED_REASON}"
        )
        return fallback
    return parts


def run(
    visit: Visit,
    *,
    use_llm: bool = True,
    model: str | None = None,
    audit_path: Path | None = None,
    bands: dict[str, tuple[float, float]] | None = None,
) -> VisitRecord:
    if not isinstance(visit, Visit):
        raise TypeError("visit must be a Visit instance")
    structured = structure_visit(visit, bands=bands)
    parts = draft(structured, use_llm=use_llm, model=model)
    record = VisitRecord(
        visit_id=visit.id,
        patient_ref=visit.patient_ref,
        service=visit.service,
        provider_role=visit.provider_role,
        visit_at=visit.visit_at,
        status="unsigned",
        what_was_done=parts.what_was_done,
        observations=parts.observations,
        vitals=structured.vitals,
        medications=list(visit.medications),
        wound_site=visit.wound_site,
        specimens=list(visit.specimens),
        follow_up=parts.follow_up,
        check_in_draft=parts.check_in_draft,
        review_flags=list(structured.flags),
        filled_from_notes=list(structured.filled_from_notes),
        draft_source=parts.source,
        model=parts.model,
        clinician_signoff_required=True,
    )
    record_draft(
        visit=visit,
        record=record,
        reason=parts.reason,
        path=audit_path or default_audit_path(),
    )
    return record
