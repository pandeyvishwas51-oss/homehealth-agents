from __future__ import annotations

import pytest

from rxtriage.models import Action, ImpliedService, RiskClass, Route
from rxtriage.triage import (
    REASON_BLANK,
    REASON_CONTROLLED,
    REASON_DELIVER,
    REASON_HIGH_RISK,
    REASON_LOW_CONFIDENCE,
    REASON_NOT_DELIVERABLE,
    REASON_SERVICE_RISK,
    REASON_SIGNOFF,
    REASON_UNKNOWN_MED,
    REASON_UNKNOWN_ROUTE,
    REASON_UNMATCHED_SERVICE,
    decide,
    decide_all,
)
from tests.helpers import make_item, make_match


def test_im_injection_delivers() -> None:
    decision = decide(make_item(), make_match())
    assert decision.action == Action.DELIVER_NOW
    assert decision.reason == REASON_DELIVER
    assert decision.confidence == 0.9


def test_low_confidence_never_delivers() -> None:
    decision = decide(make_item(confidence=0.4), make_match(), low_confidence_threshold=0.7)
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_LOW_CONFIDENCE


@pytest.mark.parametrize("name", ["", "unknown", "illegible", "unreadable", "n/a", "none", "?"])
def test_blank_or_unreadable_name_goes_to_review(name: str) -> None:
    decision = decide(make_item(name), make_match(medication_known=False))
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_BLANK


def test_not_deliverable_when_catalog_blocks_home() -> None:
    match = make_match(
        home_deliverable=False,
        medication_high_risk=True,
        constraints=["Refer to an infusion center"],
        service_id="chemo_infusion",
    )
    decision = decide(
        make_item("cisplatin", route=Route.IV, service=ImpliedService.INFUSION),
        match,
    )
    assert decision.action == Action.NOT_DELIVERABLE
    assert REASON_NOT_DELIVERABLE in decision.reason
    assert "Refer to an infusion center" in decision.reason


def test_not_deliverable_without_constraint_text() -> None:
    match = make_match(home_deliverable=False, constraints=[])
    decision = decide(make_item("cisplatin"), match)
    assert decision.action == Action.NOT_DELIVERABLE
    assert decision.reason == REASON_NOT_DELIVERABLE


def test_unknown_route_on_injection_goes_to_review() -> None:
    item = make_item(route=Route.UNKNOWN, service=ImpliedService.INJECTION)
    decision = decide(item, make_match())
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_UNKNOWN_ROUTE


def test_unknown_route_on_infusion_goes_to_review() -> None:
    item = make_item("normal saline", route=Route.UNKNOWN, service=ImpliedService.INFUSION)
    decision = decide(item, make_match(requires_doctor_signoff=True))
    assert decision.reason == REASON_UNKNOWN_ROUTE


def test_controlled_substance_never_delivers() -> None:
    item = make_item("oxycodone", route=Route.ORAL, service=ImpliedService.NONE)
    match = make_match(medication_controlled=True, service_id="oral_med_dropoff")
    decision = decide(item, match)
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_CONTROLLED


def test_high_risk_medication_never_delivers() -> None:
    item = make_item("vancomycin", route=Route.IV, service=ImpliedService.INFUSION)
    match = make_match(
        medication_high_risk=True,
        requires_doctor_signoff=True,
        risk_class=RiskClass.HIGH,
    )
    decision = decide(item, match)
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_HIGH_RISK


def test_unknown_medication_goes_to_review() -> None:
    item = make_item("zorvaxetil", route=Route.ORAL, service=ImpliedService.NONE)
    match = make_match(medication_known=False, service_id="oral_med_dropoff")
    decision = decide(item, match)
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_UNKNOWN_MED


def test_unmatched_service_goes_to_review() -> None:
    match = make_match(catalog_matched=False, service_id=None, service_name=None)
    decision = decide(make_item(), match)
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_UNMATCHED_SERVICE


def test_iv_without_signoff_uses_catalog_constraint() -> None:
    item = make_item("normal saline", route=Route.IV, service=ImpliedService.INFUSION)
    match = make_match(
        requires_doctor_signoff=True,
        risk_class=RiskClass.HIGH,
        constraints=["IV infusion needs a nurse plus prior doctor sign-off"],
        service_id="iv_infusion",
    )
    decision = decide(item, match, doctor_signoff_present=False)
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert "sign-off" in decision.reason.lower()


def test_iv_without_signoff_falls_back_to_generic_reason() -> None:
    item = make_item("normal saline", route=Route.IV, service=ImpliedService.INFUSION)
    match = make_match(requires_doctor_signoff=True, risk_class=RiskClass.HIGH, constraints=[])
    decision = decide(item, match, doctor_signoff_present=False)
    assert decision.reason == REASON_SIGNOFF


def test_infusion_requires_signoff_even_if_flag_false() -> None:
    item = make_item("normal saline", route=Route.IV, service=ImpliedService.INFUSION)
    match = make_match(requires_doctor_signoff=False, risk_class=RiskClass.LOW, constraints=[])
    decision = decide(item, match, doctor_signoff_present=False)
    assert decision.reason == REASON_SIGNOFF


def test_iv_with_signoff_still_blocked_when_service_risk_is_high() -> None:
    item = make_item("normal saline", route=Route.IV, service=ImpliedService.INFUSION)
    match = make_match(
        requires_doctor_signoff=True,
        risk_class=RiskClass.HIGH,
        constraints=["IV infusion needs a nurse plus prior doctor sign-off"],
    )
    decision = decide(item, match, doctor_signoff_present=True)
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW
    assert decision.reason == REASON_SERVICE_RISK


def test_low_risk_infusion_delivers_only_with_signoff() -> None:
    item = make_item("normal saline", route=Route.IV, service=ImpliedService.INFUSION)
    match = make_match(
        requires_doctor_signoff=True,
        risk_class=RiskClass.LOW,
        constraints=["prior doctor sign-off"],
        service_id="iv_infusion",
    )
    blocked = decide(item, match, doctor_signoff_present=False)
    allowed = decide(item, match, doctor_signoff_present=True)
    assert blocked.action == Action.NEEDS_DOCTOR_REVIEW
    assert allowed.action == Action.DELIVER_NOW


def test_lab_draw_does_not_need_a_medication_name() -> None:
    item = make_item(
        "CBC",
        strength=None,
        route=Route.UNKNOWN,
        frequency=None,
        service=ImpliedService.LAB_DRAW,
    )
    match = make_match(
        medication_known=False,
        service_id="lab_draw",
        service_name="Lab draw",
        constraints=[],
    )
    decision = decide(item, match)
    assert decision.action == Action.DELIVER_NOW


def test_lab_draw_unmatched_still_reviews() -> None:
    item = make_item("CBC", route=Route.UNKNOWN, service=ImpliedService.LAB_DRAW)
    match = make_match(catalog_matched=False, medication_known=False, service_id=None)
    decision = decide(item, match)
    assert decision.reason == REASON_UNMATCHED_SERVICE


def test_oral_low_risk_delivers() -> None:
    item = make_item("amoxicillin", route=Route.ORAL, service=ImpliedService.NONE)
    match = make_match(service_id="oral_med_dropoff", service_name="Oral drop-off")
    decision = decide(item, match)
    assert decision.action == Action.DELIVER_NOW


def test_threshold_boundary_is_inclusive() -> None:
    item = make_item(confidence=0.7)
    below = decide(make_item(confidence=0.699), make_match(), low_confidence_threshold=0.7)
    at = decide(item, make_match(), low_confidence_threshold=0.7)
    assert below.action == Action.NEEDS_DOCTOR_REVIEW
    assert at.action == Action.DELIVER_NOW


def test_decide_all_pairs_items_and_matches() -> None:
    items = [make_item(), make_item("oxycodone", route=Route.ORAL, service=ImpliedService.NONE)]
    matches = [make_match(), make_match(medication_controlled=True)]
    decisions = decide_all(items, matches)
    assert [d.action for d in decisions] == [Action.DELIVER_NOW, Action.NEEDS_DOCTOR_REVIEW]


def test_decide_all_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        decide_all([make_item()], [])


def test_engine_never_auto_approves_high_risk_or_controlled() -> None:
    risky = [
        decide(make_item("vanco"), make_match(medication_high_risk=True)),
        decide(make_item("oxy"), make_match(medication_controlled=True)),
        decide(make_item(confidence=0.1), make_match()),
    ]
    assert all(d.action != Action.DELIVER_NOW for d in risky)
