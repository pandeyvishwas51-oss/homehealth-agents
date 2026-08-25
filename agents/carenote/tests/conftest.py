"""Shared factories for synthetic visits."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from carenote.models import MedicationGiven, Visit, Vitals

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
DAY = datetime(2026, 8, 24, 10, 15, 0)


def make_vitals(**overrides) -> Vitals:
    data = {
        "temperature_f": 98.4,
        "systolic_mmhg": 122,
        "diastolic_mmhg": 80,
        "heart_rate_bpm": 76,
        "spo2_percent": 97.0,
        "respiratory_rate": 16,
    }
    data.update(overrides)
    return Vitals.model_validate(data)


def make_med(**overrides) -> MedicationGiven:
    data = {
        "name": "insulin lispro",
        "dose": "4 units",
        "route": "SQ",
        "site": "left abdomen",
    }
    data.update(overrides)
    return MedicationGiven.model_validate(data)


def make_visit(**overrides) -> Visit:
    data = {
        "id": "vis-test",
        "patient_ref": "Patient-Z00",
        "service": "injection",
        "provider_role": "RN",
        "notes": "Gave insulin as ordered. Site clean.",
        "visit_at": DAY,
        "vitals": make_vitals(),
        "medications": [make_med()],
    }
    data.update(overrides)
    return Visit.model_validate(data)


@pytest.fixture
def complete_injection() -> Visit:
    return make_visit()


@pytest.fixture
def wound_without_site() -> Visit:
    return make_visit(
        id="vis-wound",
        service="wound_care",
        medications=[],
        wound_site=None,
        notes="Dressing change on a lower limb. Temp recorded.",
        vitals=make_vitals(),
    )
