from __future__ import annotations

from pathlib import Path

import pytest

from rxtriage.models import Action
from rxtriage.pipeline import run_triage
from rxtriage.safety import (
    REASON_RXSAFETY_BOXED,
    REASON_RXSAFETY_CLINICIAN,
    REASON_RXSAFETY_MAJOR_INTERACTION,
    REASON_RXSAFETY_NOT_HOME,
    overlay_all,
    overlay_decision,
)
from rxtriage.triage import decide
from tests.helpers import SAMPLES, make_item, make_match


@pytest.fixture
def audit_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    log = tmp_path / "audit.jsonl"
    monkeypatch.setenv("RXTRIAGE_AUDIT_LOG", str(log))
    monkeypatch.delenv("RXTRIAGE_RXSAFETY", raising=False)
    return log


class FakeLookup:
    def __init__(self, cards: dict[str, dict]) -> None:
        self.cards = {k.lower(): v for k, v in cards.items()}
        self.calls: list[str] = []

    def lookup(self, name: str) -> dict | None:
        self.calls.append(name)
        return self.cards.get(name.strip().lower())


def _card(**overrides: object) -> dict:
    payload = {
        "boxed_warning": {"present": False, "text": "", "cite": {"source": "openfda_label", "url": "https://api.fda.gov", "section": "boxed_warning", "retrieved_at": "t"}},
        "home_care_suitability": {"level": "home_ok", "reasons": [], "cites": []},
        "interactions": [],
    }
    payload.update(overrides)
    return payload


def test_fallback_without_lookup_matches_static() -> None:
    item = make_item("amoxicillin")
    match = make_match(service_id="oral_med_dropoff")
    static = decide(item, match)
    updated, notices = overlay_decision(static, None)
    assert updated.action == static.action
    assert updated.reason == static.reason
    assert notices == []


def test_overlay_clinician_only_escalates_deliver_now() -> None:
    item = make_item("amoxicillin")
    match = make_match(service_id="oral_med_dropoff")
    static = decide(item, match)
    assert static.action == Action.DELIVER_NOW
    updated, _ = overlay_decision(static, _card(home_care_suitability={"level": "clinician_only", "reasons": ["boxed"], "cites": []}))
    assert updated.action == Action.NEEDS_DOCTOR_REVIEW
    assert updated.reason == REASON_RXSAFETY_CLINICIAN


def test_overlay_not_home_blocks() -> None:
    item = make_item("amoxicillin")
    match = make_match(service_id="oral_med_dropoff")
    static = decide(item, match)
    updated, _ = overlay_decision(static, _card(home_care_suitability={"level": "not_home", "reasons": [], "cites": []}))
    assert updated.action == Action.NOT_DELIVERABLE
    assert updated.reason == REASON_RXSAFETY_NOT_HOME


def test_overlay_never_relaxes_high_risk() -> None:
    item = make_item("vancomycin")
    match = make_match(medication_high_risk=True)
    static = decide(item, match)
    assert static.action == Action.NEEDS_DOCTOR_REVIEW
    updated, _ = overlay_decision(static, _card(home_care_suitability={"level": "home_ok", "reasons": [], "cites": []}))
    assert updated.action == Action.NEEDS_DOCTOR_REVIEW
    assert updated.reason == static.reason


def test_major_interaction_with_patient_meds_escalates() -> None:
    item = make_item("amoxicillin")
    match = make_match(service_id="oral_med_dropoff")
    static = decide(item, match)
    card = _card(
        interactions=[
            {"with_drug": "ibuprofen", "severity": "major", "mechanism": "bleeding", "cite": {"source": "openfda_label", "url": "u", "section": "drug_interactions", "retrieved_at": "t"}}
        ]
    )
    updated, _ = overlay_decision(static, card, patient_meds=["ibuprofen"])
    assert updated.action == Action.NEEDS_DOCTOR_REVIEW
    assert REASON_RXSAFETY_MAJOR_INTERACTION in updated.reason


def test_boxed_warning_escalates_clear_home_item() -> None:
    item = make_item("amoxicillin")
    match = make_match(service_id="oral_med_dropoff")
    static = decide(item, match)
    updated, _ = overlay_decision(static, _card(boxed_warning={"present": True, "text": "x", "cite": {}}))
    assert updated.action == Action.NEEDS_DOCTOR_REVIEW
    assert updated.reason == REASON_RXSAFETY_BOXED


def test_pipeline_uses_mocked_rxsafety(audit_env: Path) -> None:
    lookup = FakeLookup(
        {
            "amoxicillin": _card(home_care_suitability={"level": "clinician_only", "reasons": ["monitor"], "cites": []}),
        }
    )
    report = run_triage(
        str(SAMPLES / "05_oral_and_lab.txt"),
        force_offline=True,
        rxsafety=True,
        safety_lookup=lookup,
        write_audit=True,
    )
    amox = [d for d in report.decisions if "amoxicillin" in d.item.medication_name.lower()]
    assert amox
    assert amox[0].action == Action.NEEDS_DOCTOR_REVIEW
    assert lookup.calls
    assert any("rxsafety overlay is on" in n for n in report.notices)


def test_pipeline_disabled_is_unchanged(audit_env: Path) -> None:
    report = run_triage(str(SAMPLES / "05_oral_and_lab.txt"), force_offline=True, rxsafety=False)
    amox = [d for d in report.decisions if "amoxicillin" in d.item.medication_name.lower()]
    assert amox
    assert amox[0].action == Action.DELIVER_NOW
    assert all("rxsafety overlay is on" not in n for n in report.notices)


def test_overlay_all_skips_failed_lookup() -> None:
    class Boom:
        def lookup(self, name: str) -> dict:
            raise RuntimeError("engine down")

    item = make_item("amoxicillin")
    match = make_match(service_id="oral_med_dropoff")
    static = decide(item, match)
    out, notices = overlay_all([static], Boom())
    assert out[0].action == Action.DELIVER_NOW
    assert notices and "engine down" in notices[0]
