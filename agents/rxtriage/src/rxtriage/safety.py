"""Optional rxsafety overlay. Absent or disabled, triage is unchanged."""

from __future__ import annotations

import os
from typing import Any, Protocol

from rxtriage.models import Action, TriageDecision

ENABLED_ENV = "RXTRIAGE_RXSAFETY"

REASON_RXSAFETY_NOT_HOME = (
    "rxsafety: home_care_suitability is not_home based on cited FDA/NIH data."
)
REASON_RXSAFETY_CLINICIAN = (
    "rxsafety: home_care_suitability is clinician_only based on cited FDA/NIH data."
)
REASON_RXSAFETY_MAJOR_INTERACTION = (
    "rxsafety: major interaction with a current medication."
)
REASON_RXSAFETY_BOXED = (
    "rxsafety: boxed warning is present; a doctor must review before home delivery."
)
NOTICE_NURSE = "rxsafety: nurse supervision is indicated for home delivery."
NOTICE_UNAVAILABLE = "rxsafety was enabled but could not be imported; using the static catalog."


class SafetySignal(Protocol):
    def lookup(self, name: str) -> dict[str, Any] | None: ...


def rxsafety_enabled(flag: bool | None = None) -> bool:
    if flag is False:
        return False
    if flag is True:
        return True
    return os.environ.get(ENABLED_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def load_safety_lookup(enabled: bool | None = None) -> SafetySignal | None:
    if not rxsafety_enabled(enabled):
        return None
    try:
        from rxsafety.engine import SafetyEngine
    except ImportError:
        return None
    engine = SafetyEngine.replay()
    return EngineLookup(engine)


class EngineLookup:
    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def lookup(self, name: str) -> dict[str, Any] | None:
        card = self.engine.card(name)
        return card.to_dict() if hasattr(card, "to_dict") else dict(card)


def overlay_decision(
    decision: TriageDecision,
    card: dict[str, Any] | None,
    *,
    patient_meds: list[str] | None = None,
) -> tuple[TriageDecision, list[str]]:
    """Make routing more cautious using rxsafety. Never auto-approve more than static rules."""

    notices: list[str] = []
    if not card:
        return decision, notices

    level = str((card.get("home_care_suitability") or {}).get("level") or "")
    boxed = bool((card.get("boxed_warning") or {}).get("present"))
    interactions = card.get("interactions") or []
    others = [m.strip().lower() for m in (patient_meds or []) if m and m.strip()]
    major_hit = _major_interaction(interactions, others, decision.item.medication_name)

    action = decision.action
    reason = decision.reason

    if level == "not_home" and action != Action.NOT_DELIVERABLE:
        action = Action.NOT_DELIVERABLE
        reason = REASON_RXSAFETY_NOT_HOME
    elif level == "clinician_only" and action == Action.DELIVER_NOW:
        action = Action.NEEDS_DOCTOR_REVIEW
        reason = REASON_RXSAFETY_CLINICIAN
    elif major_hit and action == Action.DELIVER_NOW:
        action = Action.NEEDS_DOCTOR_REVIEW
        reason = REASON_RXSAFETY_MAJOR_INTERACTION + f" ({major_hit})"
    elif boxed and action == Action.DELIVER_NOW:
        action = Action.NEEDS_DOCTOR_REVIEW
        reason = REASON_RXSAFETY_BOXED
    elif level == "nurse_supervised" and action == Action.DELIVER_NOW:
        notices.append(NOTICE_NURSE)

    if action == decision.action and reason == decision.reason:
        updated = decision
    else:
        updated = decision.model_copy(update={"action": action, "reason": reason})
    return updated, notices


def overlay_all(
    decisions: list[TriageDecision],
    lookup: SafetySignal | None,
    *,
    patient_meds: list[str] | None = None,
) -> tuple[list[TriageDecision], list[str]]:
    if lookup is None:
        return decisions, []
    notices: list[str] = []
    out: list[TriageDecision] = []
    for decision in decisions:
        try:
            card = lookup.lookup(decision.item.medication_name)
        except Exception as exc:
            notices.append(f"rxsafety lookup failed for {decision.item.medication_name}: {exc}")
            out.append(decision)
            continue
        updated, extra = overlay_decision(decision, card, patient_meds=patient_meds)
        out.append(updated)
        notices.extend(extra)
    return out, notices


def _major_interaction(interactions: list[Any], others: list[str], drug: str) -> str | None:
    if not others:
        return None
    for item in interactions:
        if not isinstance(item, dict):
            continue
        if str(item.get("severity") or "").lower() != "major":
            continue
        partner = str(item.get("with_drug") or "").lower()
        for other in others:
            if not other or other == drug.strip().lower():
                continue
            if other in partner or partner in other:
                return other
            if "nsaid" in partner and other in {"ibuprofen", "naproxen", "aspirin"}:
                return other
    return None
