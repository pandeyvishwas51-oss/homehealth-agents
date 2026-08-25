"""Intake validation for VisitRequest and related models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dispatch.models import TimeWindow, VisitRequest, format_plan
from dispatch.agent import run

from tests.conftest import make_provider, make_request, window


def test_window_end_must_follow_start():
    with pytest.raises(ValidationError):
        TimeWindow(
            start=window(9, 0, 12, 0).start,
            end=window(9, 0, 12, 0).start,
        )


def test_unknown_service_rejected():
    with pytest.raises(ValidationError, match="unknown services"):
        make_request(services=["massage"])


def test_empty_services_rejected():
    with pytest.raises(ValidationError):
        make_request(services=[])


def test_duration_cannot_exceed_window():
    with pytest.raises(ValidationError, match="duration_minutes"):
        make_request(duration_minutes=400, window=window(9, 0, 10, 0))


def test_format_plan_without_conflicts(tmp_path):
    plan = run(
        make_request(),
        [make_provider(current_load=0)],
        use_llm=False,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.conflicts == []
    text = format_plan(plan)
    assert "Conflict flags" not in text


def test_format_plan_close_call_without_named_next(tmp_path):
    from dispatch.models import DispatchPlan

    plan = DispatchPlan(
        request_id="vis-x",
        recommended=[],
        explanation="none",
        explanation_source="rules",
        close_call=True,
        close_call_with=None,
    )
    assert "Close call: yes" in plan.to_summary()


def test_format_plan_no_recommendation(tmp_path):
    plan = run(
        make_request(),
        [],
        use_llm=False,
        audit_path=tmp_path / "a.jsonl",
    )
    text = format_plan(plan)
    assert "No eligible provider" in text
    assert "Ops confirmation required" in text
    assert plan.to_summary() == text


def test_format_plan_with_conflicts(tmp_path):
    from tests.conftest import cred

    lapsed = make_provider(
        id="prov-lapsed",
        name="Lapsed RN",
        credentials=[cred("rn_license", "2026-01-01")],
    )
    good = make_provider(id="prov-good", name="Good RN", home_area="999002")
    plan = run(
        make_request(special_instructions="Ring twice."),
        [lapsed, good],
        use_llm=False,
        audit_path=tmp_path / "a.jsonl",
    )
    text = plan.to_summary()
    assert "Ring twice." in text
    assert "lapsed_credential" in text
    assert "Ranked alternatives" in text


def test_package_version():
    from dispatch import __version__

    assert __version__ == "0.1.0"
