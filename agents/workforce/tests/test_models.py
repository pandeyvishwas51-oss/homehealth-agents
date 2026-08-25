"""Intake validation for providers, forecasts, and plan formatting."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from workforce.models import (
    DemandForecast,
    ProposedShift,
    WorkedShift,
    WorkforcePlan,
    area_label,
    format_plan,
)
from workforce.agent import run

from tests.conftest import make_block, make_forecast, make_intake, make_provider, make_shift


def test_shift_end_must_follow_start():
    with pytest.raises(ValidationError, match="end_hour"):
        WorkedShift(
            date=date(2026, 8, 22),
            area="999001",
            block="morning",
            start_hour=12,
            end_hour=8,
        )


def test_proposed_shift_end_must_follow_start():
    with pytest.raises(ValidationError, match="end_hour"):
        ProposedShift(
            provider_id="p",
            date=date(2026, 8, 24),
            area="999001",
            block="afternoon",
            start_hour=16,
            end_hour=12,
        )


def test_shift_fills_clock_and_hours():
    shift = make_shift(block="evening")
    assert shift.start_hour == 16
    assert shift.end_hour == 20
    assert shift.hours == 4.0


def test_proposed_shift_keeps_explicit_hours_and_clock():
    shift = ProposedShift(
        provider_id="p",
        date=date(2026, 8, 24),
        area="999001",
        block="morning",
        hours=3,
        start_hour=8,
        end_hour=11,
    )
    assert shift.hours == 3
    assert shift.start_hour == 8
    assert shift.end_hour == 11


def test_forecast_horizon_end_before_start():
    with pytest.raises(ValidationError, match="horizon_end"):
        DemandForecast(
            horizon_start=date(2026, 8, 25),
            horizon_end=date(2026, 8, 24),
            blocks=[],
        )


def test_forecast_block_outside_horizon():
    with pytest.raises(ValidationError, match="outside the forecast horizon"):
        DemandForecast(
            horizon_start=date(2026, 8, 24),
            horizon_end=date(2026, 8, 24),
            blocks=[make_block(day=date(2026, 8, 25))],
        )


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        make_provider(not_a_field=1)


def test_area_label_known_and_unknown():
    assert "Ridgeport Central" in area_label("999001")
    assert area_label("000000") == "000000"


def test_format_plan_empty_sections():
    plan = WorkforcePlan(
        generated_at=datetime.now(timezone.utc),
        as_of=date(2026, 8, 22),
        summary="quiet day",
        explanation_source="rules",
        model="xai/grok-4.6",
    )
    text = plan.to_summary()
    assert text == format_plan(plan)
    assert "Coverage\n  none" in text
    assert "Compliance\n  none" in text
    assert "Wellbeing\n  none" in text
    assert "Suggested actions\n  none" in text
    assert "Draft messages" not in text
    assert "xai/grok-4.6" in text
    assert "Ops confirmation required" in text


def test_format_plan_sample_has_flags(tmp_path, sample_intake):
    plan = run(sample_intake, use_llm=False, audit_path=tmp_path / "a.jsonl")
    text = plan.to_summary()
    assert "understaffed" in text
    assert "Tara Bedi" in text
    assert "scheduled after expiry" in text
    assert "burnout_consecutive_days" in text
    assert "Draft messages" in text
    assert "do not send" in text
    assert "Ridgeport Central" in text


def test_package_version():
    from workforce import __version__

    assert __version__ == "0.1.0"


def test_intake_planning_config_passthrough():
    intake = make_intake(weekly_hours_cap=40, expiry_warning_days=14)
    config = intake.planning_config()
    assert config.weekly_hours_cap == 40
    assert config.expiry_warning_days == 14
    assert config.as_of == intake.as_of


def test_horizon_equal_start_and_end_allowed():
    forecast = make_forecast(make_block(day=date(2026, 8, 24)))
    assert forecast.horizon_start == forecast.horizon_end
