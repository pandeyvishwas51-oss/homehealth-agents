"""Shared factories for synthetic providers, forecasts, and intake."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from workforce.models import (
    Credential,
    DemandBlock,
    DemandForecast,
    PlanningConfig,
    ProposedShift,
    Provider,
    TimeBlock,
    WorkedShift,
    WorkforceIntake,
)

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
AS_OF = date(2026, 8, 22)


def cred(kind: str = "rn_license", expires: str = "2027-12-31") -> Credential:
    year, month, day = (int(part) for part in expires.split("-"))
    return Credential(kind=kind, expires_on=date(year, month, day))


def make_shift(
    day: date | None = None,
    area: str = "999001",
    block: str = "morning",
    hours: float | None = None,
    start_hour: int | None = None,
    end_hour: int | None = None,
) -> WorkedShift:
    data: dict = {
        "date": day or AS_OF,
        "area": area,
        "block": block,
    }
    if hours is not None:
        data["hours"] = hours
    if start_hour is not None:
        data["start_hour"] = start_hour
    if end_hour is not None:
        data["end_hour"] = end_hour
    return WorkedShift.model_validate(data)


def make_block(
    day: date | None = None,
    area: str = "999001",
    block: str = "morning",
    visits: int = 4,
    skill: str | None = "nursing",
    hours_per_visit: float | None = None,
) -> DemandBlock:
    data: dict = {
        "date": day or date(2026, 8, 24),
        "area": area,
        "block": block,
        "expected_visits": visits,
        "required_skill": skill,
    }
    if hours_per_visit is not None:
        data["hours_per_visit"] = hours_per_visit
    return DemandBlock.model_validate(data)


def make_forecast(*blocks: DemandBlock, start: date | None = None, end: date | None = None) -> DemandForecast:
    rows = list(blocks) if blocks else [make_block()]
    dates = [item.date for item in rows]
    return DemandForecast(
        horizon_start=start or min(dates),
        horizon_end=end or max(dates),
        blocks=rows,
    )


def make_config(**overrides) -> PlanningConfig:
    data = {
        "as_of": AS_OF,
        "expiry_warning_days": 30,
        "weekly_hours_cap": 48.0,
        "consecutive_days_cap": 6,
        "min_rest_hours": 11.0,
        "low_utilization": 0.4,
        "hours_per_visit": 1.0,
        "lookback_days": 14,
    }
    data.update(overrides)
    return PlanningConfig.model_validate(data)


def make_provider(**overrides) -> Provider:
    data = {
        "id": "prov-test",
        "name": "Test Provider",
        "skills": ["nursing"],
        "credentials": [cred()],
        "contracted_hours_per_week": 40,
        "home_area": "999001",
        "recent_shifts": [],
        "notes": "",
    }
    data.update(overrides)
    return Provider.model_validate(data)


def make_proposed(
    provider_id: str = "prov-test",
    day: date | None = None,
    area: str = "999001",
    block: str = "morning",
    hours: float | None = None,
) -> ProposedShift:
    data: dict = {
        "provider_id": provider_id,
        "date": day or date(2026, 8, 24),
        "area": area,
        "block": block,
    }
    if hours is not None:
        data["hours"] = hours
    return ProposedShift.model_validate(data)


def make_intake(**overrides) -> WorkforceIntake:
    data = {
        "as_of": AS_OF,
        "providers": [make_provider()],
        "forecast": make_forecast(),
        "proposed_shifts": [],
    }
    data.update(overrides)
    return WorkforceIntake.model_validate(data)


@pytest.fixture
def as_of() -> date:
    return AS_OF


@pytest.fixture
def sample_intake() -> WorkforceIntake:
    return WorkforceIntake.model_validate_json((SAMPLES / "input.json").read_text())
