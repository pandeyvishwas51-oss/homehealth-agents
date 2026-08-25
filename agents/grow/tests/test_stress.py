"""Stress, malformed-input, and network-failure tests. No live HTTP."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from grow.agent import (
    ConsentError,
    LlmResult,
    _extract_llm_result,
    attach_drafts,
    call_llm,
    draft_is_safe,
    draft_message,
    generate_plan,
    has_llm_credentials,
    resolve_model,
    template_body,
)
from grow.audit import append_record, log_draft
from grow.cli import format_summary, load_intake, main
from grow.models import (
    DraftedMessage,
    GrowthPlan,
    OutreachKind,
    Patient,
    ReactivationTarget,
    ReferralCandidate,
    Segment,
)
from grow.segmenting import (
    SegmentConfig,
    build_plan,
    classify,
    days_since,
    frequency_component,
    recency_component,
    require_unique_patient_ids,
    score_parts,
    service_value,
)
from helpers import AS_OF, make_patient

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "patients.json"


def _row(
    patient_id: str = "P-1",
    *,
    last_visit: str = "2026-08-01",
    visit_count: int = 4,
    area: str = "Harbourview",
    opted_in: bool = True,
    **extra: object,
) -> dict[str, object]:
    data: dict[str, object] = {
        "id": patient_id,
        "last_visit": last_visit,
        "visit_count": visit_count,
        "service_types": ["nursing"],
        "area": area,
        "opted_in": opted_in,
    }
    data.update(extra)
    return data


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _fake_choice(content: object, finish_reason: str = "stop", refusal: object = None) -> SimpleNamespace:
    return SimpleNamespace(
        finish_reason=finish_reason,
        message=SimpleNamespace(content=content, refusal=refusal),
    )


# --- Patient / model edges -------------------------------------------------


def test_blank_and_whitespace_id_and_area_rejected() -> None:
    with pytest.raises(ValidationError):
        Patient(id="", last_visit=AS_OF, visit_count=1, area="X", opted_in=True)
    with pytest.raises(ValidationError, match="blank"):
        Patient(id="   ", last_visit=AS_OF, visit_count=1, area="X", opted_in=True)
    with pytest.raises(ValidationError, match="blank"):
        Patient(id="P-1", last_visit=AS_OF, visit_count=1, area="  ", opted_in=True)


def test_id_and_area_are_stripped() -> None:
    patient = Patient(
        id="  P-1  ",
        last_visit=AS_OF,
        visit_count=1,
        area="  Harbourview  ",
        opted_in=True,
    )
    assert patient.id == "P-1"
    assert patient.area == "Harbourview"


def test_bool_is_rejected_for_numeric_fields() -> None:
    with pytest.raises(ValidationError, match="boolean"):
        Patient.model_validate(_row(visit_count=True))  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="boolean"):
        Patient.model_validate(_row(satisfaction=True))


def test_missing_and_extra_patient_fields() -> None:
    with pytest.raises(ValidationError):
        Patient.model_validate({"id": "P-1", "last_visit": "2026-08-01", "visit_count": 1, "area": "X"})
    patient = Patient.model_validate(_row(phone="999", nickname="x"))
    assert patient.id == "P-1"
    assert not hasattr(patient, "phone")


def test_wrong_types_and_boundary_numbers() -> None:
    with pytest.raises(ValidationError):
        Patient.model_validate(_row(visit_count="many"))
    with pytest.raises(ValidationError):
        Patient.model_validate(_row(visit_count=-1))
    with pytest.raises(ValidationError):
        Patient.model_validate(_row(satisfaction=0.99))
    with pytest.raises(ValidationError):
        Patient.model_validate(_row(satisfaction=5.01))
    with pytest.raises(ValidationError):
        Patient.model_validate(_row(last_visit="2026-08"))
    edge = Patient.model_validate(_row(visit_count=0, satisfaction=1.0))
    assert edge.visit_count == 0
    assert edge.satisfaction == 1.0
    top = Patient.model_validate(_row(satisfaction=5.0))
    assert top.satisfaction == 5.0


def test_unicode_emoji_and_control_chars_in_text_fields() -> None:
    patient = Patient(
        id="P-医院-🏥",
        last_visit=AS_OF,
        visit_count=3,
        service_types=[" Nursing ", "नर्सिंग"],
        area="Northgate\tWest\n🏥",
        opted_in=True,
    )
    assert "🏥" in patient.id
    assert patient.service_types == ["nursing", "नर्सिंग"]
    body = template_body(OutreachKind.REACTIVATION, Segment.ACTIVE, patient)
    assert "🏥" in body


def test_service_types_drop_empty_and_non_strings_fail() -> None:
    patient = Patient.model_validate(_row(service_types=["", "  ", "nursing", "nursing"]))
    assert patient.service_types == ["nursing"]
    with pytest.raises(ValidationError):
        Patient.model_validate(_row(service_types=[123]))
    with pytest.raises(ValidationError):
        Patient.model_validate(_row(service_types=None))


# --- Intake parser ---------------------------------------------------------


def test_load_intake_rejects_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_intake(path)

    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_intake(empty)

    trailing = tmp_path / "trail.json"
    trailing.write_text('{"patients": [] ,}', encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_intake(trailing)


def test_load_intake_rejects_html_and_csv(tmp_path: Path) -> None:
    html = tmp_path / "page.html"
    html.write_text("<html><body>patients</body></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_intake(html)

    csv = tmp_path / "mixed.csv"
    csv.write_text("id,last_visit,visit_count\nP-1,2026-08-01,4\nP-2,yes,?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_intake(csv)


def test_load_intake_rejects_wrong_root_and_patients_shape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="JSON list"):
        load_intake(_write(tmp_path / "n.json", 1))
    with pytest.raises(ValueError, match="JSON list"):
        load_intake(_write(tmp_path / "t.json", True))
    with pytest.raises(ValueError, match="patients"):
        load_intake(_write(tmp_path / "null.json", {"patients": None}))
    with pytest.raises(ValueError, match="patients"):
        load_intake(_write(tmp_path / "obj.json", {"patients": {"id": "P-1"}}))
    with pytest.raises(ValueError, match="patients"):
        load_intake(_write(tmp_path / "str.json", {"patients": "nope"}))


def test_load_intake_rejects_non_object_rows_and_bad_as_of(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="index 1"):
        load_intake(_write(tmp_path / "row.json", [_row(), "extra"]))
    with pytest.raises(ValueError, match="index 0"):
        load_intake(_write(tmp_path / "nullrow.json", [None]))
    with pytest.raises(ValueError, match="Invalid as_of"):
        load_intake(_write(tmp_path / "asof.json", {"as_of": "not-a-date", "patients": [_row()]}))
    with pytest.raises(ValueError, match="Invalid patient at index 0"):
        load_intake(_write(tmp_path / "badrow.json", [_row(visit_count="many")]))


def test_load_intake_rejects_duplicate_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Duplicate patient id"):
        load_intake(_write(tmp_path / "dup.json", [_row("P-1"), _row("P-1", area="Lakeside")]))


def test_load_intake_utf8_bom_and_rejects_utf16(tmp_path: Path) -> None:
    bom = tmp_path / "bom.json"
    bom.write_bytes("\ufeff".encode("utf-8") + json.dumps([_row()]).encode("utf-8"))
    patients, as_of = load_intake(bom)
    assert patients[0].id == "P-1"
    assert as_of is None

    wide = tmp_path / "wide.json"
    wide.write_bytes(json.dumps([_row()]).encode("utf-16"))
    with pytest.raises(ValueError, match="UTF-8"):
        load_intake(wide)


def test_load_intake_duplicate_json_keys_use_last_value(tmp_path: Path) -> None:
    path = tmp_path / "keys.json"
    path.write_text(
        '{"as_of": "2020-01-01", "as_of": "2026-08-22", "patients": ['
        + json.dumps(_row())
        + "]}",
        encoding="utf-8",
    )
    _patients, as_of = load_intake(path)
    assert as_of == date(2026, 8, 22)


def test_load_intake_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_intake(tmp_path / "nope.json")


def test_load_intake_unicode_payload(tmp_path: Path) -> None:
    patients, _as_of = load_intake(
        _write(tmp_path / "uni.json", [_row("P-देव", area="मुंबई 😎")])
    )
    assert patients[0].id == "P-देव"
    assert "😎" in patients[0].area


# --- Segment config and scoring --------------------------------------------


def test_segment_config_rejects_negative_and_nonfinite() -> None:
    with pytest.raises(ValueError, match="active_days"):
        SegmentConfig(as_of=AS_OF, active_days=-1)
    with pytest.raises(ValueError, match="lapse_days"):
        SegmentConfig(as_of=AS_OF, lapse_days=-5)
    with pytest.raises(ValueError, match="recency_weight"):
        SegmentConfig(as_of=AS_OF, recency_weight=-0.1)
    with pytest.raises(ValueError, match="frequency_weight"):
        SegmentConfig(as_of=AS_OF, frequency_weight=float("nan"))
    with pytest.raises(ValueError, match="value_weight"):
        SegmentConfig(as_of=AS_OF, value_weight=float("inf"))
    with pytest.raises(ValueError, match="service value"):
        SegmentConfig(as_of=AS_OF, service_values={"nursing": float("nan")})


def test_require_unique_patient_ids() -> None:
    require_unique_patient_ids([make_patient("A", days=1, visits=3)])
    with pytest.raises(ValueError, match="Duplicate"):
        require_unique_patient_ids(
            [make_patient("A", days=1, visits=3), make_patient("A", days=2, visits=4)]
        )


def test_build_plan_rejects_duplicate_ids(config: SegmentConfig) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        build_plan(
            [make_patient("A", days=40, visits=5), make_patient("A", days=40, visits=5)],
            config,
        )


def test_build_plan_empty_roster(config: SegmentConfig) -> None:
    plan = build_plan([], config)
    assert plan.counts["total"] == 0
    assert plan.reactivation == []
    assert plan.referrals == []
    assert plan.excluded_from_outreach == []


def test_date_min_max_and_zero_visits(config: SegmentConfig) -> None:
    ancient = Patient(
        id="P-OLD",
        last_visit=date.min,
        visit_count=10,
        service_types=["nursing"],
        area="X",
        opted_in=True,
    )
    future = Patient(
        id="P-NEW",
        last_visit=date.max,
        visit_count=0,
        service_types=[],
        area="Y",
        opted_in=True,
    )
    assert days_since(ancient, config.as_of) > 0
    assert classify(ancient, config) is Segment.CHURNED
    assert recency_component(days_since(ancient, config.as_of)) > 0
    assert classify(future, config) is Segment.NEW
    assert frequency_component(0) == 0.0


def test_recency_stays_positive_for_huge_gaps() -> None:
    value = recency_component(10**18)
    assert 0 < value <= 1
    assert math.isfinite(value)
    overflow = recency_component(10**400)
    assert 0 < overflow <= 1
    assert math.isfinite(overflow)
    underflow = recency_component(10**308)
    assert 0 < underflow <= 1
    assert math.isfinite(underflow)


def test_frequency_caps_huge_visit_counts() -> None:
    assert frequency_component(10**12) == 1.0
    assert frequency_component(10**400) == 1.0
    recency, frequency, value, total = score_parts(
        make_patient("P-H", days=40, visits=10**9, services=["infusion"]),
        SegmentConfig(as_of=AS_OF),
    )
    assert frequency == 1.0
    assert math.isfinite(total)


def test_service_value_unknown_and_empty() -> None:
    assert service_value([]) == 0.30
    assert service_value(["???", "also_unknown"]) == 0.40


def test_classify_boundaries(config: SegmentConfig) -> None:
    assert classify(make_patient("N", days=30, visits=2), config) is Segment.NEW
    assert classify(make_patient("A", days=30, visits=3), config) is Segment.ACTIVE
    assert classify(make_patient("L", days=31, visits=3), config) is Segment.LAPSING
    assert classify(make_patient("L2", days=90, visits=3), config) is Segment.LAPSING
    assert classify(make_patient("C", days=91, visits=3), config) is Segment.CHURNED
    assert classify(make_patient("C2", days=31, visits=2), config) is Segment.CHURNED


def test_thousands_of_patients_stay_correct(config: SegmentConfig) -> None:
    patients = [
        make_patient(
            f"P-{index:05d}",
            days=index % 220,
            visits=(index % 18) + 1,
            services=["nursing"] if index % 2 == 0 else ["general"],
            satisfaction=4.2 if index % 5 == 0 else None,
            opted_in=index % 11 != 0,
            area="Westfield" if index % 3 else "Lakeside",
        )
        for index in range(4000)
    ]
    plan = build_plan(patients, config)
    assert plan.counts["total"] == 4000
    listed = [pid for ids in plan.segments.values() for pid in ids]
    assert len(listed) == 4000
    assert len(set(listed)) == 4000
    opted_out = {patient.id for patient in patients if not patient.opted_in}
    outreach = {row.patient_id for row in plan.reactivation} | {
        row.patient_id for row in plan.referrals
    }
    assert outreach.isdisjoint(opted_out)
    assert plan.counts["opted_in"] + plan.counts["excluded_from_outreach"] == 4000
    assert plan.counts["reactivation"] == len(plan.reactivation)
    scores = [row.score for row in plan.reactivation]
    assert scores == sorted(scores, reverse=True)


def test_very_long_strings_do_not_break_plan_or_summary(
    config: SegmentConfig, tmp_path: Path
) -> None:
    area = ("Northgate-🏥-" * 4000) + ("ब" * 2000)
    patient = make_patient("P-LONG", days=40, visits=8, area=area, services=["nursing"] * 50)
    plan = generate_plan([patient], config, use_llm=False, audit_path=tmp_path / "long.jsonl")
    text = format_summary(plan)
    assert "P-LONG" in text
    assert patient.area in plan.reactivation[0].area
    assert len(plan.drafts[0].body) > 1000


# --- CLI summary -----------------------------------------------------------


def test_format_summary_empty_reasons_does_not_crash() -> None:
    plan = GrowthPlan(
        as_of=AS_OF,
        generated_at=datetime(2026, 8, 22, tzinfo=timezone.utc),
        windows={"active_days": 30},
        counts={"total": 1, "opted_in": 1, "excluded_from_outreach": 0},
        segments={"active": [], "lapsing": ["P-1"], "churned": [], "new": []},
        reactivation=[
            ReactivationTarget(
                patient_id="P-1",
                segment=Segment.LAPSING,
                score=0.5,
                days_since_visit=40,
                visit_count=5,
                service_types=[],
                area="X",
                reasons=[],
            )
        ],
        referrals=[
            ReferralCandidate(
                patient_id="P-2",
                days_since_visit=3,
                visit_count=8,
                satisfaction=4.5,
                service_types=["nursing"],
                area="Y",
                reasons=[],
            )
        ],
        drafts=[],
        excluded_from_outreach=[],
    )
    text = format_summary(plan)
    assert "P-1" in text
    assert "P-2" in text


def test_format_summary_unicode_and_empty_segments() -> None:
    plan = GrowthPlan(
        as_of=AS_OF,
        generated_at=datetime(2026, 8, 22, tzinfo=timezone.utc),
        windows={},
        counts={},
        segments={},
        reactivation=[],
        referrals=[],
        drafts=[
            DraftedMessage(
                patient_id="P-😎",
                kind=OutreachKind.REFERRAL,
                body="Hello.\nनमस्ते",
                source="template",
                model="template",
                stop_reason="template",
                reason="no_llm_key_or_disabled",
            )
        ],
        excluded_from_outreach=[],
    )
    text = format_summary(plan)
    assert "नमस्ते" in text
    assert "P-😎" in text


def test_main_invalid_json_is_clear(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        main(["plan", str(path), "--no-llm", "--audit", str(tmp_path / "a.jsonl")])


# --- Agent / LLM (mocked, no network) --------------------------------------


def test_no_key_fallback_and_anthropic_env_flag() -> None:
    assert has_llm_credentials({}) is False
    assert has_llm_credentials({"ANTHROPIC_API_KEY": "sk-ant-dummy"}) is True
    assert (
        has_llm_credentials(
            {"ANTHROPIC_API_KEY": "sk-ant-dummy", "GROW_FORCE_TEMPLATES": "yes"}
        )
        is False
    )
    assert resolve_model({"GROW_LLM_MODEL": "anthropic/claude-sonnet-4-5"}) == (
        "anthropic/claude-sonnet-4-5"
    )


def test_extract_dict_response_and_anthropic_content_blocks() -> None:
    as_dict = _extract_llm_result(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "Hello from Meadowview Home Care.", "refusal": None},
                }
            ]
        },
        "anthropic/claude-sonnet-4-5",
    )
    assert as_dict.text == "Hello from Meadowview Home Care."
    assert as_dict.stop_reason == "stop"

    blocks = _extract_llm_result(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=[
                            {"type": "text", "text": "Hello from Meadowview Home Care."},
                            {"type": "text", "text": "Reply if you want care."},
                        ],
                        refusal=None,
                    ),
                )
            ]
        ),
        "anthropic/claude-sonnet-4-5",
    )
    assert blocks.text is not None
    assert "Hello from Meadowview Home Care." in blocks.text
    assert "Reply if you want care." in blocks.text


def test_extract_malformed_model_responses() -> None:
    empty = _extract_llm_result(None, "m")
    assert empty.text is None and empty.stop_reason == "empty"

    number = _extract_llm_result(42, "m")
    assert number.text is None

    choices_str = _extract_llm_result(SimpleNamespace(choices="abc"), "m")
    assert choices_str.text is None
    assert choices_str.stop_reason == "empty"

    content_int = _extract_llm_result(
        SimpleNamespace(choices=[_fake_choice(123)]), "m"
    )
    assert content_int.text is None

    empty_blocks = _extract_llm_result(
        SimpleNamespace(choices=[_fake_choice([{"type": "tool_use", "id": "1"}])]),
        "m",
    )
    assert empty_blocks.text is None

    string_blocks = _extract_llm_result(
        SimpleNamespace(choices=[_fake_choice(["Hello from Meadowview Home Care.", "  Reply if you want.  "])]),
        "m",
    )
    assert string_blocks.text == "Hello from Meadowview Home Care.\nReply if you want."

    object_blocks = _extract_llm_result(
        SimpleNamespace(
            choices=[
                _fake_choice([SimpleNamespace(type="text", text="Block text here.")])
            ]
        ),
        "m",
    )
    assert object_blocks.text == "Block text here."

    dict_choice = _extract_llm_result(
        SimpleNamespace(
            choices=[{"finish_reason": "stop", "message": {"content": "  Hi  "}}]
        ),
        "m",
    )
    assert dict_choice.text == "Hi"


def test_extract_refusal_stop_reasons() -> None:
    refused = _extract_llm_result(
        {"choices": [{"finish_reason": "stop", "message": {"content": "x", "refusal": "no"}}]},
        "anthropic/claude-sonnet-4-5",
    )
    assert refused.text is None
    assert refused.stop_reason == "refusal"

    filtered = _extract_llm_result(
        {"choices": [{"finish_reason": "content_filter", "message": {"content": "x"}}]},
        "m",
    )
    assert filtered.text is None
    assert filtered.stop_reason == "content_filter"


def test_draft_message_malformed_response_falls_back(monkeypatch, config: SegmentConfig) -> None:
    patient = make_patient("P-L", days=40, visits=8)
    monkeypatch.setattr(
        "grow.agent.call_llm",
        lambda *args, **kwargs: LlmResult(text=None, stop_reason="empty", model="xai/grok-4.6"),
    )
    draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert draft.source == "template"
    assert draft.reason == "llm_refusal_or_empty"


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out"),
        ConnectionError("connection reset"),
        OSError("network unreachable"),
    ],
)
def test_llm_transport_errors_fall_back_to_template(
    monkeypatch, config: SegmentConfig, exc: Exception
) -> None:
    patient = make_patient("P-L", days=40, visits=8)

    def boom(*args: object, **kwargs: object) -> object:
        raise exc

    monkeypatch.setattr("grow.agent._completion", boom)
    draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert draft.source == "template"
    assert draft.reason.startswith("llm_error:")
    assert "guaranteed" not in draft.body.lower()


def test_http_4xx_and_5xx_fall_back(monkeypatch, config: SegmentConfig) -> None:
    patient = make_patient("P-L", days=40, visits=8)

    class HttpError(Exception):
        def __init__(self, status: int) -> None:
            super().__init__(f"HTTP {status}")
            self.status_code = status

    for status in (400, 401, 403, 404, 429, 500, 502, 503):
        monkeypatch.setattr(
            "grow.agent._completion",
            lambda *args, status=status, **kwargs: (_ for _ in ()).throw(HttpError(status)),
        )
        draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
        assert draft.source == "template"
        assert "HttpError" in draft.reason


def test_empty_and_partial_llm_responses(monkeypatch, config: SegmentConfig) -> None:
    patient = make_patient("P-L", days=40, visits=8)

    monkeypatch.setattr(
        "grow.agent._completion",
        lambda *args, **kwargs: SimpleNamespace(choices=[]),
    )
    empty = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert empty.source == "template"

    monkeypatch.setattr(
        "grow.agent._completion",
        lambda *args, **kwargs: SimpleNamespace(choices=[_fake_choice("   ")]),
    )
    blank = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert blank.source == "template"

    monkeypatch.setattr(
        "grow.agent._completion",
        lambda *args, **kwargs: SimpleNamespace(
            choices=[_fake_choice("Hello from Meadowview Home Care. Reply if you want care.")]
        ),
    )
    ok = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert ok.source == "llm"


def test_call_llm_timeout_is_not_swallowed_at_call_site(monkeypatch) -> None:
    patient = make_patient("P-L", days=40, visits=8)

    def boom(*args: object, **kwargs: object) -> object:
        raise TimeoutError("deadline")

    monkeypatch.setattr("grow.agent._completion", boom)
    with pytest.raises(TimeoutError):
        call_llm(OutreachKind.REACTIVATION, Segment.LAPSING, patient, "xai/grok-4.6")


def test_attach_drafts_unknown_patient_fails_loudly(
    config: SegmentConfig, tmp_path: Path
) -> None:
    present = make_patient("P-L", days=40, visits=8)
    plan = build_plan([present], config)
    with pytest.raises(ValueError, match="unknown patient"):
        attach_drafts(
            plan, [], config, use_llm=False, audit_path=tmp_path / "a.jsonl"
        )


def test_attach_drafts_duplicate_roster_fails(
    config: SegmentConfig, tmp_path: Path
) -> None:
    twins = [make_patient("P-L", days=40, visits=8), make_patient("P-L", days=40, visits=9)]
    plan = GrowthPlan(
        as_of=AS_OF,
        generated_at=datetime.now(timezone.utc),
        windows={},
        counts={},
        segments={"lapsing": ["P-L"], "active": [], "churned": [], "new": []},
        reactivation=[
            ReactivationTarget(
                patient_id="P-L",
                segment=Segment.LAPSING,
                score=0.4,
                days_since_visit=40,
                visit_count=8,
                service_types=["nursing"],
                area="Westfield",
                reasons=["x"],
            )
        ],
        referrals=[],
    )
    with pytest.raises(ValueError, match="Duplicate"):
        attach_drafts(plan, twins, config, use_llm=False, audit_path=tmp_path / "a.jsonl")


def test_consent_error_on_opted_out_draft(config: SegmentConfig) -> None:
    with pytest.raises(ConsentError):
        draft_message(
            make_patient("P-NO", days=40, visits=8, opted_in=False),
            OutreachKind.REACTIVATION,
            config,
            use_llm=False,
        )


def test_draft_is_safe_edges() -> None:
    assert draft_is_safe("") is True
    assert draft_is_safe("Hello from Meadowview Home Care. 🏥") is True
    assert draft_is_safe("GUARANTEED results") is False
    assert draft_is_safe("Please diagnose this") is False


def test_generate_plan_with_llm_error_still_drafts(
    monkeypatch, config: SegmentConfig, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "grow.agent.call_llm",
        lambda *args, **kwargs: (_ for _ in ()).throw(ConnectionError("down")),
    )
    roster = [
        make_patient("P-LAP", days=40, visits=8),
        make_patient("P-ACT", days=5, visits=8, satisfaction=4.7),
    ]
    plan = generate_plan(roster, config, use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert plan.drafts
    assert all(row.source == "template" for row in plan.drafts)


def test_completion_forwards_timeout(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_completion(model: str, messages: list[dict[str, str]], timeout: int = 0) -> object:
        captured["model"] = model
        captured["timeout"] = timeout
        captured["messages"] = messages
        return SimpleNamespace(choices=[])

    monkeypatch.setattr("litellm.completion", fake_completion)
    from grow.agent import _completion

    _completion("xai/grok-4.6", [{"role": "user", "content": "hi"}])
    assert captured["timeout"] == 30
    assert captured["model"] == "xai/grok-4.6"


# --- Audit -----------------------------------------------------------------


def test_audit_roundtrip_unicode_and_long_body(tmp_path: Path, config: SegmentConfig) -> None:
    patient = make_patient("P-देव", days=40, visits=8, area="मुंबई\n🏥")
    draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=False)
    path = tmp_path / "audit.jsonl"
    written = log_draft(path, patient, Segment.LAPSING, draft)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == written
    assert loaded["inputs"]["area"] == patient.area
    assert "🏥" in loaded["draft"]


def test_append_record_control_characters(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    append_record(path, {"draft": "line\x00break\t\n", "n": 1})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["draft"] == "line\x00break\t\n"


def test_sample_file_still_loads() -> None:
    patients, as_of = load_intake(SAMPLES)
    assert as_of == date(2026, 8, 22)
    assert len(patients) >= 10
    plan = build_plan(patients, SegmentConfig(as_of=as_of or AS_OF))
    assert "P-1003" in plan.excluded_from_outreach
