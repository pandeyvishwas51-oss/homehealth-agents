"""Deterministic triage engine. Pure functions. No network. No API key."""

from __future__ import annotations

from rxtriage.models import Action, ImpliedService, RiskClass, Route, RxItem, ServiceMatch, TriageDecision

REASON_LOW_CONFIDENCE = (
    "Low extraction confidence; a doctor must interpret the prescription."
)
REASON_BLANK = "Medication name is missing or unreadable."
REASON_NOT_DELIVERABLE = (
    "Catalog lists this service as not deliverable in the home setting."
)
REASON_CONTROLLED = "Controlled substance; never auto-approved for home delivery."
REASON_HIGH_RISK = "High-risk medication; a doctor must review before any home visit."
REASON_UNKNOWN_MED = "Unknown or unmatched medication."
REASON_UNMATCHED_SERVICE = "No matching home-deliverable service in the catalog."
REASON_SIGNOFF = "IV or infusion requires prior doctor sign-off; none is on file."
REASON_SERVICE_RISK = "Catalog risk class is not low; never auto-approved."
REASON_DELIVER = (
    "Catalog-matched low-risk home service with adequate extraction confidence."
)
REASON_UNKNOWN_ROUTE = "Route is unknown; a doctor must confirm before scheduling."

_BLANK_NAMES = {"", "unknown", "illegible", "unreadable", "n/a", "none", "?"}


def decide(
    item: RxItem,
    match: ServiceMatch,
    *,
    low_confidence_threshold: float = 0.7,
    doctor_signoff_present: bool = False,
) -> TriageDecision:
    """Route one item to deliver_now, needs_doctor_review, or not_deliverable.

    deliver_now is a narrow allow-list. Any clinical risk, ambiguity, or missing
    sign-off goes to needs_doctor_review. The engine never auto-approves a
    high-risk or controlled item.
    """

    if not 0.0 <= low_confidence_threshold <= 1.0:
        raise ValueError("low_confidence_threshold must be between 0 and 1")

    def _review(reason: str) -> TriageDecision:
        return TriageDecision(
            action=Action.NEEDS_DOCTOR_REVIEW,
            reason=reason,
            confidence=item.confidence,
            item=item,
            match=match,
        )

    def _block(reason: str) -> TriageDecision:
        return TriageDecision(
            action=Action.NOT_DELIVERABLE,
            reason=reason,
            confidence=item.confidence,
            item=item,
            match=match,
        )

    if item.confidence < low_confidence_threshold:
        return _review(REASON_LOW_CONFIDENCE)

    is_lab = item.implied_service == ImpliedService.LAB_DRAW
    name_key = item.medication_name.strip().lower()
    if not is_lab and name_key in _BLANK_NAMES:
        return _review(REASON_BLANK)

    if match.catalog_matched and not match.home_deliverable:
        extra = f" {match.constraints[0]}" if match.constraints else ""
        return _block(REASON_NOT_DELIVERABLE + extra)

    if item.route == Route.UNKNOWN and item.implied_service in {
        ImpliedService.INJECTION,
        ImpliedService.INFUSION,
    }:
        return _review(REASON_UNKNOWN_ROUTE)

    if match.medication_controlled:
        return _review(REASON_CONTROLLED)

    if match.medication_high_risk:
        return _review(REASON_HIGH_RISK)

    if not is_lab and not match.medication_known:
        return _review(REASON_UNKNOWN_MED)

    if not match.catalog_matched:
        return _review(REASON_UNMATCHED_SERVICE)

    needs_iv_signoff = match.requires_doctor_signoff or item.implied_service == ImpliedService.INFUSION
    if needs_iv_signoff and not doctor_signoff_present:
        if match.constraints:
            return _review(match.constraints[0])
        return _review(REASON_SIGNOFF)

    if match.risk_class != RiskClass.LOW:
        return _review(REASON_SERVICE_RISK)

    return TriageDecision(
        action=Action.DELIVER_NOW,
        reason=REASON_DELIVER,
        confidence=item.confidence,
        item=item,
        match=match,
    )


def decide_all(
    items: list[RxItem],
    matches: list[ServiceMatch],
    *,
    low_confidence_threshold: float = 0.7,
    doctor_signoff_present: bool = False,
) -> list[TriageDecision]:
    if len(items) != len(matches):
        raise ValueError("items and matches must be the same length")
    return [
        decide(
            item,
            match,
            low_confidence_threshold=low_confidence_threshold,
            doctor_signoff_present=doctor_signoff_present,
        )
        for item, match in zip(items, matches, strict=True)
    ]
