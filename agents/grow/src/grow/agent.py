"""Optional LLM drafting layer. Falls back to templates when no key is set."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from grow.audit import DEFAULT_AUDIT_PATH, log_draft
from grow.models import (
    DraftedMessage,
    GrowthPlan,
    OutreachKind,
    Patient,
    Segment,
)
from grow.segmenting import (
    SegmentConfig,
    build_plan,
    classify,
    consented,
    require_unique_patient_ids,
)

DEFAULT_MODEL = "xai/grok-4.6"

API_KEY_ENV_VARS = (
    "XAI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GROQ_API_KEY",
    "AZURE_API_KEY",
    "GEMINI_API_KEY",
    "LITELLM_API_KEY",
)

FORCE_TEMPLATES_ENV = "GROW_FORCE_TEMPLATES"
MODEL_ENV = "GROW_LLM_MODEL"

REFUSAL_STOP_REASONS = {
    "refusal",
    "content_filter",
    "content_filter_policy",
}

UNSAFE_PHRASES = (
    "guaranteed",
    "cure",
    "cures",
    "act now",
    "limited time",
    "last chance",
    "diagnos",
    "prescribe",
    "discount expires",
    "you must",
    "do not miss",
)

SYSTEM_PROMPT = """You write short outreach drafts for a home healthcare operations team.
A person on the team reviews and sends every message. You do not send anything.

Rules:
- Two to four short sentences. Plain language.
- No medical claims, diagnoses, treatment promises, or clinical advice.
- No pressure, guilt, fear, fake urgency, or countdown offers.
- Do not invent personal facts beyond the fields given.
- Do not ask the patient for clinical details.
- If the request is unsafe or asks for clinical advice, refuse.

The draft is the message the team might send. Do not add a title or commentary."""


class ConsentError(ValueError):
    """Raised when a draft is requested for a patient who has not opted in."""


@dataclass(frozen=True)
class LlmResult:
    text: str | None
    stop_reason: str
    model: str


def has_llm_credentials(env: dict[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    if str(source.get(FORCE_TEMPLATES_ENV, "")).strip().lower() in {"1", "true", "yes"}:
        return False
    return any(str(source.get(name, "")).strip() for name in API_KEY_ENV_VARS)


def resolve_model(env: dict[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    return str(source.get(MODEL_ENV, DEFAULT_MODEL)).strip() or DEFAULT_MODEL


def template_body(kind: OutreachKind, segment: Segment, patient: Patient) -> str:
    area = patient.area
    if kind is OutreachKind.REFERRAL:
        return (
            f"Hello from Meadowview Home Care. Thank you for trusting us with care in {area}. "
            "If someone you know needs home care, and you are comfortable sharing our "
            "contact details, they can reach the team the same way you do. "
            "Only if it feels right."
        )
    if segment is Segment.LAPSING:
        return (
            f"Hello from Meadowview Home Care. It has been a little while since we last visited "
            f"you in {area}. If you would like to book home care again, reply to this "
            "message and the team will help you find a time. There is no need to reply "
            "if you do not need care right now."
        )
    return (
        f"Hello from Meadowview Home Care. It has been some time since we last visited you in "
        f"{area}. If you would like to start home care again, reply to this message "
        "and the team will help. There is no obligation."
    )


def _user_prompt(kind: OutreachKind, segment: Segment, patient: Patient) -> str:
    satisfaction = (
        "unknown" if patient.satisfaction is None else f"{patient.satisfaction:.1f}/5"
    )
    services = ", ".join(patient.service_types) if patient.service_types else "none listed"
    if kind is OutreachKind.REFERRAL:
        task = (
            "Write a short referral ask. Thank them. Invite them to share Meadowview Home Care "
            "with someone they know only if they want to. Do not offer rewards."
        )
    else:
        task = (
            "Write a short reactivation check-in. Invite them to book only if they "
            "want care again. Do not pressure them."
        )
    return (
        f"{task}\n"
        f"Segment: {segment.value}\n"
        f"Area: {patient.area}\n"
        f"Last visit: {patient.last_visit.isoformat()}\n"
        f"Visit count: {patient.visit_count}\n"
        f"Services: {services}\n"
        f"Satisfaction: {satisfaction}\n"
        "The patient opted in to outreach."
    )


def _completion(model: str, messages: list[dict[str, str]]) -> object:
    from litellm import completion

    return completion(model=model, messages=messages, timeout=30)


def _get(value: object, name: str) -> object:
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _iter_choices(response: object) -> list[object]:
    choices = _get(response, "choices")
    if isinstance(choices, (list, tuple)):
        return list(choices)
    return []


def _message_text(content: object) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        text = content.strip()
        return text or None
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                piece = block.strip()
            elif isinstance(block, dict):
                raw = block.get("text")
                piece = raw.strip() if isinstance(raw, str) else ""
            else:
                raw = getattr(block, "text", None)
                piece = raw.strip() if isinstance(raw, str) else ""
            if piece:
                parts.append(piece)
        joined = "\n".join(parts).strip()
        return joined or None
    return None


def _extract_llm_result(response: object, model: str) -> LlmResult:
    choices = _iter_choices(response)
    if not choices:
        return LlmResult(text=None, stop_reason="empty", model=model)
    choice = choices[0]
    stop_reason = _get(choice, "finish_reason") or "stop"
    message = _get(choice, "message")
    refusal = _get(message, "refusal") if message is not None else None
    if refusal:
        return LlmResult(text=None, stop_reason="refusal", model=model)
    if str(stop_reason) in REFUSAL_STOP_REASONS:
        return LlmResult(text=None, stop_reason=str(stop_reason), model=model)
    content = _get(message, "content") if message is not None else None
    text = _message_text(content)
    if not text:
        return LlmResult(text=None, stop_reason=str(stop_reason or "empty"), model=model)
    return LlmResult(text=text, stop_reason=str(stop_reason), model=model)


def call_llm(kind: OutreachKind, segment: Segment, patient: Patient, model: str) -> LlmResult:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_prompt(kind, segment, patient)},
    ]
    response = _completion(model, messages)
    return _extract_llm_result(response, model)


def draft_is_safe(body: str) -> bool:
    lowered = body.lower()
    return not any(phrase in lowered for phrase in UNSAFE_PHRASES)


def make_template_draft(
    kind: OutreachKind,
    segment: Segment,
    patient: Patient,
    *,
    reason: str,
    stop_reason: str = "template",
    model: str = "template",
) -> DraftedMessage:
    return DraftedMessage(
        patient_id=patient.id,
        kind=kind,
        body=template_body(kind, segment, patient),
        source="template",
        model=model,
        stop_reason=stop_reason,
        reason=reason,
    )


def draft_message(
    patient: Patient,
    kind: OutreachKind,
    config: SegmentConfig,
    *,
    use_llm: bool | None = None,
    model: str | None = None,
) -> DraftedMessage:
    if not consented(patient):
        raise ConsentError(
            f"Refusing to draft outreach for {patient.id}: opted_in is false."
        )
    segment = classify(patient, config)
    allow_llm = has_llm_credentials() if use_llm is None else use_llm
    chosen_model = model or resolve_model()
    if not allow_llm:
        return make_template_draft(
            kind, segment, patient, reason="no_llm_key_or_disabled"
        )
    try:
        result = call_llm(kind, segment, patient, chosen_model)
    except Exception as exc:  # noqa: BLE001 - any LLM failure becomes a template
        return make_template_draft(
            kind,
            segment,
            patient,
            reason=f"llm_error:{type(exc).__name__}",
            stop_reason="error",
            model=chosen_model,
        )
    if result.stop_reason in REFUSAL_STOP_REASONS or result.text is None:
        return make_template_draft(
            kind,
            segment,
            patient,
            reason="llm_refusal_or_empty",
            stop_reason=result.stop_reason,
            model=result.model,
        )
    if not draft_is_safe(result.text):
        return make_template_draft(
            kind,
            segment,
            patient,
            reason="unsafe_draft_fallback",
            stop_reason=result.stop_reason,
            model=result.model,
        )
    return DraftedMessage(
        patient_id=patient.id,
        kind=kind,
        body=result.text,
        source="llm",
        model=result.model,
        stop_reason=result.stop_reason,
        reason="llm",
    )


def attach_drafts(
    plan: GrowthPlan,
    patients: list[Patient],
    config: SegmentConfig,
    *,
    use_llm: bool | None = None,
    model: str | None = None,
    audit_path: Path | None = None,
) -> GrowthPlan:
    require_unique_patient_ids(patients)
    by_id = {patient.id: patient for patient in patients}
    drafts: list[DraftedMessage] = []
    log_path = audit_path or DEFAULT_AUDIT_PATH

    def _draft(patient_id: str, kind: OutreachKind) -> None:
        patient = by_id.get(patient_id)
        if patient is None:
            raise ValueError(f"Plan references unknown patient id {patient_id!r}")
        if not consented(patient):
            return
        segment = classify(patient, config)
        draft = draft_message(
            patient, kind, config, use_llm=use_llm, model=model
        )
        log_draft(log_path, patient, segment, draft)
        drafts.append(draft)

    for target in plan.reactivation:
        _draft(target.patient_id, OutreachKind.REACTIVATION)
    for candidate in plan.referrals:
        _draft(candidate.patient_id, OutreachKind.REFERRAL)

    return plan.model_copy(update={"drafts": drafts})


def generate_plan(
    patients: list[Patient],
    config: SegmentConfig,
    *,
    use_llm: bool | None = None,
    model: str | None = None,
    audit_path: Path | None = None,
) -> GrowthPlan:
    plan = build_plan(patients, config)
    return attach_drafts(
        plan,
        patients,
        config,
        use_llm=use_llm,
        model=model,
        audit_path=audit_path,
    )
