"""Stress, malformed input, and boundary cases. No real network."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from workforce.agent import (
    _message_content,
    detect_model,
    explain_and_draft,
    parse_bundle,
    run,
)
from workforce.audit import record_recommendation
from workforce.cli import load_intake, load_json, main
from workforce.models import (
    CoverageStatus,
    DemandBlock,
    DemandForecast,
    PlanningConfig,
    ProposedShift,
    Provider,
    TimeBlock,
    WorkedShift,
    WorkforceIntake,
    WorkforcePlan,
    area_label,
    format_plan,
)
from workforce.planning import (
    ShiftView,
    available_hours_for_block,
    consecutive_streak,
    coverage_status,
    demand_hours,
    iso_week_key,
    lookback_hours,
    overnight_rest_hours,
    plan_workforce,
    remaining_weekly_hours,
    shift_from_worked,
)
from tests.conftest import (
    AS_OF,
    cred,
    make_block,
    make_config,
    make_forecast,
    make_intake,
    make_provider,
    make_shift,
)


def _clear_keys(monkeypatch) -> None:
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "WORKFORCE_MODEL"):
        monkeypatch.delenv(name, raising=False)


def _empty_forecast(**overrides) -> DemandForecast:
    data = {
        "horizon_start": date(2026, 8, 24),
        "horizon_end": date(2026, 8, 24),
        "blocks": [],
    }
    data.update(overrides)
    return DemandForecast.model_validate(data)


# --- empty, missing, wrong types, extra fields ---


def test_intake_missing_required_fields():
    with pytest.raises(ValidationError):
        WorkforceIntake.model_validate({})
    with pytest.raises(ValidationError):
        WorkforceIntake.model_validate(
            {"as_of": "2026-08-22", "providers": [], "forecast": None}
        )
    with pytest.raises(ValidationError):
        Provider.model_validate({"id": "p"})


def test_none_and_empty_string_fields_rejected():
    with pytest.raises(ValidationError):
        make_provider(id="")
    with pytest.raises(ValidationError):
        make_provider(name="")
    with pytest.raises(ValidationError):
        make_provider(home_area="")
    with pytest.raises(ValidationError):
        WorkedShift.model_validate(
            {"date": "2026-08-22", "area": "", "block": "morning"}
        )
    with pytest.raises(ValidationError):
        WorkforceIntake.model_validate(
            {
                "as_of": None,
                "providers": [make_provider().model_dump(mode="json")],
                "forecast": make_forecast().model_dump(mode="json"),
            }
        )


def test_wrong_types_rejected():
    with pytest.raises(ValidationError):
        WorkforceIntake.model_validate(
            {
                "as_of": "2026-08-22",
                "providers": "not-a-list",
                "forecast": make_forecast().model_dump(mode="json"),
            }
        )
    with pytest.raises(ValidationError):
        make_provider(skills="nursing")
    with pytest.raises(ValidationError):
        make_block(visits="many")
    with pytest.raises(ValidationError):
        make_shift(hours="four")
    with pytest.raises(ValidationError):
        make_config(as_of="tomorrow")


def test_null_optional_list_rejected():
    payload = make_intake().model_dump(mode="json")
    payload["proposed_shifts"] = None
    with pytest.raises(ValidationError):
        WorkforceIntake.model_validate(payload)


def test_extra_fields_on_nested_models():
    payload = make_intake().model_dump(mode="json")
    payload["mystery"] = 1
    with pytest.raises(ValidationError):
        WorkforceIntake.model_validate(payload)
    payload = make_forecast().model_dump(mode="json")
    payload["blocks"][0]["extra"] = True
    with pytest.raises(ValidationError):
        DemandForecast.model_validate(payload)


def test_empty_providers_and_empty_forecast():
    result = plan_workforce([], _empty_forecast(), make_config())
    assert result.coverage == []
    assert result.compliance == []
    assert result.wellbeing == []
    assert result.suggested_actions == []


def test_empty_providers_with_demand_is_understaffed():
    result = plan_workforce(
        [],
        make_forecast(make_block(visits=3)),
        make_config(),
    )
    assert len(result.coverage) == 1
    assert result.coverage[0].available_hours == 0
    assert result.coverage[0].status is CoverageStatus.UNDERSTAFFED
    assert result.coverage[0].gap_hours == 3.0


def test_zero_visits_with_staff_is_overstaffed():
    result = plan_workforce(
        [make_provider()],
        make_forecast(make_block(visits=0, skill=None)),
        make_config(),
    )
    assert result.coverage[0].status is CoverageStatus.OVERSTAFFED
    assert result.coverage[0].demand_hours == 0


# --- numeric and date boundaries ---


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weekly_hours_cap": 0},
        {"weekly_hours_cap": -1},
        {"consecutive_days_cap": 0},
        {"lookback_days": 0},
        {"low_utilization": -0.01},
        {"low_utilization": 1.01},
        {"hours_per_visit": 0},
        {"hours_per_visit": -2},
        {"min_rest_hours": -0.1},
        {"expiry_warning_days": -1},
    ],
)
def test_config_rejects_out_of_range(kwargs):
    with pytest.raises(ValidationError):
        make_config(**kwargs)


def test_config_accepts_boundary_values():
    config = make_config(
        expiry_warning_days=0,
        consecutive_days_cap=1,
        min_rest_hours=0,
        low_utilization=0,
        lookback_days=1,
        hours_per_visit=0.01,
        weekly_hours_cap=0.01,
    )
    result = plan_workforce([make_provider()], make_forecast(), config)
    assert result.coverage


def test_negative_and_zero_hours_rejected():
    with pytest.raises(ValidationError):
        make_shift(hours=0)
    with pytest.raises(ValidationError):
        make_shift(hours=-1)
    with pytest.raises(ValidationError):
        make_provider(contracted_hours_per_week=-0.1)
    with pytest.raises(ValidationError):
        make_block(visits=-1)


def test_inf_and_nan_hours_rejected():
    with pytest.raises(ValidationError):
        make_shift(hours=float("inf"))
    with pytest.raises(ValidationError):
        make_shift(hours=float("nan"))
    with pytest.raises(ValidationError):
        make_provider(contracted_hours_per_week=float("inf"))
    with pytest.raises(ValidationError):
        make_config(hours_per_visit=float("inf"))
    with pytest.raises(ValidationError):
        make_config(weekly_hours_cap=float("nan"))
    with pytest.raises(ValidationError):
        ProposedShift.model_validate(
            {
                "provider_id": "p",
                "date": "2026-08-24",
                "area": "999001",
                "block": "morning",
                "hours": float("inf"),
            }
        )


def test_clock_bounds():
    with pytest.raises(ValidationError):
        make_shift(start_hour=-1, end_hour=8)
    with pytest.raises(ValidationError):
        make_shift(start_hour=24, end_hour=25)
    with pytest.raises(ValidationError):
        make_shift(start_hour=8, end_hour=0)
    ok = make_shift(start_hour=0, end_hour=24, hours=24)
    assert ok.start_hour == 0
    assert ok.end_hour == 24


def test_date_min_and_max_do_not_crash():
    forecast = DemandForecast(
        horizon_start=date.min,
        horizon_end=date.max,
        blocks=[
            DemandBlock(
                date=date.min,
                area="999001",
                block=TimeBlock.MORNING,
                expected_visits=1,
            ),
            DemandBlock(
                date=date.max,
                area="999001",
                block=TimeBlock.EVENING,
                expected_visits=1,
            ),
        ],
    )
    provider = make_provider(
        credentials=[cred("rn_license", "0001-01-01")],
        recent_shifts=[
            WorkedShift(
                date=date.min,
                area="999001",
                block="morning",
                hours=4,
            )
        ],
    )
    result = plan_workforce(
        [provider],
        forecast,
        make_config(as_of=date.min, lookback_days=14),
    )
    assert len(result.coverage) == 2
    assert iso_week_key(date.min)
    assert iso_week_key(date.max)
    assert consecutive_streak([date.min, date.max]) == 1


def test_expiry_on_as_of_is_expiring_soon_not_expired():
    provider = make_provider(
        credentials=[cred("rn_license", AS_OF.isoformat())],
    )
    result = plan_workforce(
        [provider],
        _empty_forecast(),
        make_config(expiry_warning_days=0),
    )
    assert result.compliance[0].status.value == "expiring_soon"
    assert result.compliance[0].days_until_expiry == 0


def test_lookback_overflow_clamps_to_date_min():
    assert lookback_hours([], date.min, 14) == 0.0
    assert lookback_hours([], AS_OF, 10**9) == 0.0
    shift = ShiftView(
        "p",
        date.min,
        "999001",
        TimeBlock.MORNING,
        4.0,
        8,
        12,
    )
    assert lookback_hours([shift], date.min, 30) == 4.0
    result = plan_workforce(
        [make_provider()],
        make_forecast(),
        make_config(lookback_days=10**8),
    )
    assert len(result.coverage) == 1


def test_demand_hours_overflow_raises():
    block = DemandBlock(
        date=date(2026, 8, 24),
        area="999001",
        block="morning",
        expected_visits=10,
        hours_per_visit=1e308,
    )
    with pytest.raises(ValueError, match="finite"):
        demand_hours(block, make_config())


def test_remaining_hours_never_negative_when_over_contract():
    provider = make_provider(
        contracted_hours_per_week=4,
        recent_shifts=[make_shift(date(2026, 8, 17), hours=12, start_hour=8, end_hour=20)],
    )
    shifts = [shift_from_worked(provider.id, item) for item in provider.recent_shifts]
    assert remaining_weekly_hours(provider, date(2026, 8, 22), shifts) == 0.0


# --- unicode, emoji, control characters ---


def test_unicode_emoji_and_control_chars_round_trip(tmp_path):
    notes = "café naïve 李 🎉\n\t\r end\x07"
    provider = make_provider(
        id="prov-李",
        name="Ana 🎉 José",
        skills=["护理", "nursing"],
        home_area="área-1",
        notes=notes,
    )
    block = make_block(area="área-1", skill="护理", visits=4)
    result = plan_workforce([provider], make_forecast(block), make_config())
    assert result.coverage[0].status is CoverageStatus.COVERED
    assert "Ana 🎉 José" in result.coverage[0].reason

    intake = make_intake(providers=[provider], forecast=make_forecast(block))
    plan = run(intake, use_llm=False, audit_path=tmp_path / "u.jsonl")
    text = format_plan(plan)
    assert "Ana 🎉 José" in text
    assert "🎉" in text
    record = json.loads((tmp_path / "u.jsonl").read_text(encoding="utf-8"))
    assert record["inputs"]["provider_ids"] == ["prov-李"]


def test_very_long_strings_stay_correct(tmp_path):
    name = ("N" * 10_000) + "🙂" + ("名" * 10_000)
    provider = make_provider(name=name, notes="x" * 50_000)
    plan = run(
        make_intake(providers=[provider]),
        use_llm=False,
        audit_path=tmp_path / "long.jsonl",
    )
    assert name in plan.to_summary()
    line = (tmp_path / "long.jsonl").read_text(encoding="utf-8").strip()
    assert line.count("\n") == 0
    parsed = json.loads(line)
    assert parsed["inputs"]["provider_count"] == 1


def test_area_label_unknown_unicode():
    assert area_label("東京") == "東京"
    assert area_label("999001").startswith("999001 ")


# --- malformed loaders ---


def test_load_json_empty_truncated_html_and_csv(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text("")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_json(empty)

    truncated = tmp_path / "trunc.json"
    truncated.write_text('{"as_of": "2026-08-22", "providers":')
    with pytest.raises(ValueError, match="not valid JSON"):
        load_json(truncated)

    html = tmp_path / "page.html"
    html.write_text("<html><body>{\"as_of\":")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_json(html)

    csv_path = tmp_path / "mixed.csv"
    csv_path.write_text("id,name,hours\n1,Ann,4\n2,Bo,oops\n")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_json(csv_path)


def test_load_json_duplicate_keys_rejected(tmp_path):
    path = tmp_path / "dup.json"
    path.write_text(
        '{"as_of": "2026-08-22", "as_of": "2026-08-23", "providers": []}'
    )
    with pytest.raises(ValueError, match="duplicate JSON key: as_of"):
        load_json(path)

    nested = tmp_path / "nested.json"
    nested.write_text(
        '{"as_of": "2026-08-22", "forecast": {"horizon_start": "2026-08-24",'
        ' "horizon_start": "2026-08-25", "horizon_end": "2026-08-25"}}'
    )
    with pytest.raises(ValueError, match="duplicate JSON key: horizon_start"):
        load_json(nested)


def test_load_json_rejects_non_utf8(tmp_path):
    path = tmp_path / "latin.json"
    path.write_bytes(b'{"note": "\xff\xfe"}')
    with pytest.raises(ValueError, match="not valid UTF-8"):
        load_json(path)


def test_load_json_utf8_bom_accepted(tmp_path):
    body = make_intake().model_dump(mode="json")
    path = tmp_path / "bom.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(body).encode("utf-8"))
    loaded = load_intake(path)
    assert loaded.as_of == AS_OF


def test_load_intake_wrapped_non_object(tmp_path):
    path = tmp_path / "wrapped.json"
    path.write_text(json.dumps({"intake": ["not", "an", "object"]}))
    with pytest.raises(ValueError, match="JSON object"):
        load_intake(path)


def test_cli_reports_malformed_and_duplicate_json(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert main(["plan", str(bad), "--no-llm"]) == 1
    assert "not valid JSON" in capsys.readouterr().err

    dup = tmp_path / "dup.json"
    dup.write_text('{"as_of": "2026-08-22", "as_of": "2026-08-23"}')
    assert main(["plan", str(dup), "--no-llm"]) == 1
    assert "duplicate JSON key" in capsys.readouterr().err


def test_parse_bundle_unicode_and_only_marker():
    summary, drafted = parse_bundle("摘要: 缺口\nDRAFT MESSAGE:\n你好 🎉")
    assert "缺口" in summary or summary == "摘要: 缺口"
    assert drafted == "你好 🎉"
    summary, drafted = parse_bundle("DRAFT MESSAGE:")
    assert summary == ""
    assert drafted is None
    summary, drafted = parse_bundle("SUMMARY:   \nDRAFT MESSAGE:\n  hi  ")
    assert summary == ""
    assert drafted == "hi"


# --- large inputs ---


def test_large_roster_stays_correct_and_finishes():
    n_providers = 800
    n_blocks = 210
    providers = [
        make_provider(
            id=f"p{i}",
            name=f"Provider {i}",
            home_area=f"{i % 10:06d}",
            skills=["nursing"],
            contracted_hours_per_week=40,
        )
        for i in range(n_providers)
    ]
    start = date(2026, 8, 24)
    blocks = []
    for i in range(n_blocks):
        day = start + timedelta(days=i // 3)
        block_name = ("morning", "afternoon", "evening")[i % 3]
        blocks.append(
            make_block(
                day=day,
                area=f"{i % 10:06d}",
                block=block_name,
                visits=2,
                skill="nursing",
            )
        )
    forecast = make_forecast(*blocks, start=start, end=start + timedelta(days=80))
    result = plan_workforce(providers, forecast, make_config())
    assert len(result.coverage) == n_blocks
    keys = [(g.area, g.date, g.block) for g in result.coverage]
    assert len(keys) == len(set(keys))
    for gap in result.coverage:
        assert gap.gap_hours == round(gap.demand_hours - gap.available_hours, 2)
        assert gap.status is coverage_status(gap.gap_hours)
        assert gap.available_hours >= 0
        assert gap.demand_hours >= 0


def test_many_recent_shifts_do_not_hang():
    days = [date(2026, 1, 1) + timedelta(days=i) for i in range(400)]
    provider = make_provider(
        contracted_hours_per_week=80,
        recent_shifts=[
            make_shift(day, hours=4, start_hour=8, end_hour=12) for day in days
        ],
    )
    result = plan_workforce([provider], make_forecast(), make_config())
    assert result.wellbeing
    streak = consecutive_streak(days)
    assert streak == 400


# --- LLM / network mocks (no real transport) ---


def _fake_response(content, finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out"),
        ConnectionError("connection refused"),
        ConnectionResetError("reset"),
        OSError("network unreachable"),
        Exception("Error code: 401 - unauthorized"),
        Exception("Error code: 403 - forbidden"),
        Exception("Error code: 404 - not found"),
        Exception("Error code: 429 - rate limited"),
        Exception("Error code: 500 - internal"),
        Exception("Error code: 502 - bad gateway"),
        Exception("Error code: 503 - unavailable"),
    ],
)
def test_llm_transport_errors_fall_back(exc, monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def boom(model, messages):
        raise exc

    monkeypatch.setattr("workforce.agent._call_llm", boom)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert plan.explanation_source == "rules"
    assert plan.needs_ops_confirmation is True


def test_llm_empty_and_partial_responses_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    cases = [
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=None),
        SimpleNamespace(choices=[None]),
        SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=None)]),
        _fake_response(""),
        _fake_response("   "),
        {},
        "not a response",
        SimpleNamespace(choices={"0": "x"}),
        SimpleNamespace(choices=7),
        _fake_response([{"no": "text"}]),
    ]
    for payload in cases:
        monkeypatch.setattr(
            "workforce.agent._call_llm", lambda model, messages, p=payload: p
        )
        plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "p.jsonl")
        assert plan.explanation_source in {"rules", "refused"}
        assert plan.summary


def test_message_content_malformed_never_raises():
    from enum import Enum

    class Finish(str, Enum):
        STOP = "stop"

    class BoomChoice:
        finish_reason = "stop"

        @property
        def message(self):
            raise RuntimeError("broken choice")

    assert _message_content(SimpleNamespace(choices={"a": 1}))[0] is None
    assert _message_content(SimpleNamespace(choices=3))[1] == "empty"
    assert _message_content(None)[1] == "empty"
    assert _message_content({"choices": [{"message": {"content": "Hi"}}]})[0] == "Hi"
    assert _message_content(
        {"choices": [{"message": {"content": {"text": "Z"}}}]}
    )[0] == "Z"
    assert _message_content(_fake_response(None))[0] is None
    assert _message_content(_fake_response(42))[0] == "42"
    assert _message_content(_fake_response({"content": 7}))[0] == "7"
    text, reason, _ = _message_content(
        SimpleNamespace(choices=[SimpleNamespace(finish_reason=None, message=None)])
    )
    assert text is None
    assert reason == "stop"
    text, reason, _ = _message_content(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=Finish.STOP,
                    message=SimpleNamespace(content="ok", refusal=None),
                )
            ]
        )
    )
    assert text == "ok"
    assert reason == "stop"
    text, reason, _ = _message_content(SimpleNamespace(choices=[BoomChoice()]))
    assert text is None
    assert reason == "error"


def test_anthropic_no_key_uses_rules(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    called = {"n": 0}

    def fake(model, messages):
        called["n"] += 1
        return _fake_response("should not run")

    monkeypatch.setattr("workforce.agent._call_llm", fake)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert called["n"] == 0
    assert plan.explanation_source == "rules"
    assert plan.model is None
    assert detect_model() is None


def test_anthropic_malformed_response_falls_back(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def fake(model, messages):
        assert model == "anthropic/claude-3-5-sonnet-latest"
        return SimpleNamespace(choices={"broken": True})

    monkeypatch.setattr("workforce.agent._call_llm", fake)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert plan.explanation_source == "rules"
    assert plan.model == "anthropic/claude-3-5-sonnet-latest"


def test_anthropic_refusal_stop_reason(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def fake(model, messages):
        return _fake_response("nope", finish_reason="refusal")

    monkeypatch.setattr("workforce.agent._call_llm", fake)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert plan.explanation_source == "refused"
    assert plan.model == "anthropic/claude-3-5-sonnet-latest"
    assert "confirm" in plan.summary.lower()


def test_blank_and_whitespace_keys_are_missing(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "\t")
    assert detect_model() is None
    assert detect_model("xai/grok-4.6") is None


def test_explain_and_draft_malformed_does_not_raise(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    result = plan_workforce([make_provider()], make_forecast(), make_config())
    monkeypatch.setattr(
        "workforce.agent._call_llm",
        lambda model, messages: SimpleNamespace(choices=object()),
    )
    text, messages, source, model = explain_and_draft(result, use_llm=True)
    assert source == "rules"
    assert text
    assert model is not None


def test_available_hours_capped_at_block_length():
    provider = make_provider(contracted_hours_per_week=40)
    hours = available_hours_for_block(
        provider, make_block(day=date(2026, 8, 24)), []
    )
    assert hours == 4.0


def test_overnight_rest_inverted_dates_is_none():
    later = shift_from_worked("p", make_shift(date(2026, 8, 22)))
    earlier = shift_from_worked("p", make_shift(date(2026, 8, 21)))
    assert overnight_rest_hours(later, earlier) is None
    assert overnight_rest_hours(later, later) is None


def test_run_empty_roster_writes_audit(tmp_path):
    intake = make_intake(providers=[], forecast=_empty_forecast())
    plan = run(intake, use_llm=False, audit_path=tmp_path / "e.jsonl")
    assert plan.coverage == []
    assert plan.needs_ops_confirmation is True
    payload = json.loads((tmp_path / "e.jsonl").read_text())
    assert payload["inputs"]["provider_count"] == 0
    assert payload["inputs"]["forecast_blocks"] == 0


def test_record_recommendation_unicode(tmp_path):
    intake = make_intake()
    plan = WorkforcePlan(
        generated_at=datetime.now(timezone.utc),
        as_of=intake.as_of,
        summary="缺口 🎉 café",
        explanation_source="rules",
    )
    path = record_recommendation(intake=intake, plan=plan, path=tmp_path / "a.jsonl")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "🎉" in payload["reason"]
