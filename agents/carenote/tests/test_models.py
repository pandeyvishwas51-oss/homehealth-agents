"""Intake validation and unsigned record rules."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from carenote import __version__
from carenote.models import (
    UNSIGNED,
    FollowUp,
    MedicationGiven,
    Visit,
    VisitRecord,
    Vitals,
    format_record,
    required_fields_for,
    service_label,
)

from tests.conftest import make_med, make_visit, make_vitals


def test_package_version():
    assert __version__ == "0.1.0"


def test_patient_ref_must_be_synthetic_label():
    with pytest.raises(ValidationError, match="Patient-"):
        make_visit(patient_ref="Jane Doe")


def test_unknown_service_rejected():
    with pytest.raises(ValidationError, match="unknown service"):
        make_visit(service="massage")


def test_blank_notes_rejected():
    with pytest.raises(ValidationError, match="notes"):
        make_visit(notes="   ")


def test_wound_site_blank_becomes_none():
    visit = make_visit(service="wound_care", medications=[], wound_site="  ")
    assert visit.wound_site is None


def test_medication_format_line():
    med = make_med(time="10:20")
    line = med.format_line()
    assert "insulin lispro" in line
    assert "10:20" in line
    assert MedicationGiven(name="saline", dose="500 mL").format_line() == (
        "saline 500 mL unspecified"
    )


def test_follow_up_items_set_needed():
    follow = FollowUp(needed=False, items=["Fill wound_site."])
    assert follow.needed is True


def test_follow_up_empty_stays_not_needed():
    follow = FollowUp(needed=False, items=[])
    assert follow.needed is False


def test_record_status_always_unsigned():
    record = VisitRecord(
        visit_id="vis-x",
        patient_ref="Patient-Z00",
        service="injection",
        provider_role="RN",
        status="signed",
        what_was_done="did the visit",
        observations="notes",
        vitals=make_vitals(),
        follow_up=FollowUp(),
        check_in_draft="hello",
        draft_source="template",
        clinician_signoff_required=False,
    )
    assert record.status == UNSIGNED
    assert record.clinician_signoff_required is True


def test_required_fields_for_each_known_service():
    assert "medications" in required_fields_for("injection")
    assert "wound_site" in required_fields_for("wound_care")
    assert "specimens" in required_fields_for("blood_draw")
    assert "vitals.temperature_f" in required_fields_for("vitals")
    assert "vitals.heart_rate_bpm" in required_fields_for("skilled_nursing")
    assert "vitals.temperature_f" in required_fields_for("infusion")


def test_service_label_fallback():
    assert service_label("wound_care") == "wound care"
    assert service_label("not-a-service") == "not-a-service"


def test_format_record_includes_optional_blocks(tmp_path):
    from carenote.agent import run

    visit = make_visit(
        wound_site="left heel",
        specimens=["cbc"],
        follow_up_hint="Recheck dressing in 3 days",
        visit_at=datetime(2026, 8, 24, 10, 15),
    )
    record = run(visit, use_llm=False, audit_path=tmp_path / "a.jsonl")
    text = format_record(record)
    assert record.to_summary() == text
    assert "Status: unsigned" in text
    assert "left heel" in text
    assert "cbc" in text
    assert "insulin lispro" in text
    assert "Check-in message (draft, not sent)" in text
    assert "Clinician sign-off required: yes" in text
    assert "Nothing was sent" in text


def test_format_record_without_flags_and_without_visit_at(tmp_path):
    from carenote.agent import run

    visit = make_visit(visit_at=None)
    record = run(visit, use_llm=False, audit_path=tmp_path / "a.jsonl")
    text = record.to_summary()
    assert "Visit at: not set" in text
    assert "Review flags: none" in text
    assert "No automated follow-up items" in text


def test_format_record_with_parsed_notes_and_flags(tmp_path):
    from carenote.agent import run

    visit = make_visit(
        service="wound_care",
        medications=[],
        wound_site=None,
        vitals=None,
        notes="Dressing change. Temp 102.8 F, HR 80, BP 118/74.",
    )
    record = run(visit, use_llm=False, audit_path=tmp_path / "a.jsonl")
    text = record.to_summary()
    assert "Parsed from notes" in text
    assert "missing_required" in text
    assert "out_of_range" in text
    assert "Follow-up (draft):" in text
    assert record.follow_up.needed is True


def test_visit_extra_field_forbidden():
    with pytest.raises(ValidationError):
        Visit(
            id="vis-x",
            patient_ref="Patient-Z00",
            service="injection",
            provider_role="RN",
            notes="ok",
            extra_thing=1,  # type: ignore[call-arg]
        )


def test_vitals_recorded_fields_order():
    vitals = Vitals(heart_rate_bpm=70, temperature_f=98.6)
    assert vitals.recorded_fields() == ["temperature_f", "heart_rate_bpm"]
