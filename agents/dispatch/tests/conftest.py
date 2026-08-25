"""Shared factories for synthetic providers and visits."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from dispatch.models import (
    Booking,
    Credential,
    Provider,
    TimeWindow,
    VisitRequest,
)

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
DAY = datetime(2026, 8, 24, 9, 0, 0)


def window(start_hour: int, start_min: int, end_hour: int, end_min: int) -> TimeWindow:
    return TimeWindow(
        start=datetime(2026, 8, 24, start_hour, start_min),
        end=datetime(2026, 8, 24, end_hour, end_min),
    )


def cred(kind: str, expires: str = "2027-12-31") -> Credential:
    year, month, day = (int(part) for part in expires.split("-"))
    return Credential(kind=kind, expires_on=date(year, month, day))


def make_provider(**overrides) -> Provider:
    data = {
        "id": "prov-test",
        "name": "Test Provider",
        "skills": ["nursing"],
        "home_area": "999001",
        "availability": [window(8, 0, 17, 0)],
        "credentials": [cred("rn_license")],
        "current_load": 0,
        "bookings": [],
    }
    data.update(overrides)
    return Provider.model_validate(data)


def make_request(**overrides) -> VisitRequest:
    data = {
        "id": "vis-test",
        "patient_label": "Patient-Z00",
        "area": "999001",
        "services": ["injection"],
        "window": window(9, 0, 12, 0),
        "priority": "routine",
        "duration_minutes": 45,
        "special_instructions": "",
    }
    data.update(overrides)
    return VisitRequest.model_validate(data)


@pytest.fixture
def morning_rn() -> Provider:
    return make_provider(
        id="prov-rn-am",
        name="Morning RN",
        skills=["nursing"],
        home_area="999001",
        availability=[window(8, 0, 13, 0)],
        current_load=1,
    )


@pytest.fixture
def xray_west() -> Provider:
    return make_provider(
        id="prov-xray",
        name="West Xray",
        skills=["xray"],
        home_area="999003",
        availability=[window(8, 0, 14, 0)],
        credentials=[cred("xray_license")],
        current_load=0,
    )
