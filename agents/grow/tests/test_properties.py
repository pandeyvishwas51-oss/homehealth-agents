"""Property tests for pure scoring, matching, policy, and intake parsing."""

from __future__ import annotations

import json
import math
import string
from datetime import date, timedelta
from pathlib import Path

from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

from grow.agent import draft_is_safe, UNSAFE_PHRASES, template_body
from grow.cli import load_intake
from grow.models import OutreachKind, Patient, Segment
from grow.segmenting import (
    DEFAULT_SERVICE_VALUES,
    EMPTY_SERVICE_VALUE,
    UNKNOWN_SERVICE_VALUE,
    SegmentConfig,
    build_plan,
    classify,
    consented,
    days_since,
    frequency_component,
    rank_reactivation,
    recency_component,
    referral_eligible,
    score_parts,
    select_referrals,
    service_value,
)
from helpers import AS_OF

SAFE_ID_CHARS = string.ascii_letters + string.digits + "-_"
SAFE_AREA_CHARS = string.ascii_letters + string.digits + " -'."


@st.composite
def segment_configs(draw: st.DrawFn) -> SegmentConfig:
    active = draw(st.integers(min_value=0, max_value=180))
    lapse = draw(st.integers(min_value=0, max_value=400))
    return SegmentConfig(
        as_of=draw(st.dates(min_value=date(1990, 1, 1), max_value=date(2040, 12, 31))),
        active_days=active,
        lapse_days=lapse,
        min_regular_visits=draw(st.integers(min_value=0, max_value=20)),
        new_max_visits=draw(st.integers(min_value=0, max_value=20)),
        satisfaction_min=draw(
            st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False)
        ),
        recency_weight=draw(
            st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False)
        ),
        frequency_weight=draw(
            st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False)
        ),
        value_weight=draw(
            st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False)
        ),
    )


@st.composite
def patients_for(draw: st.DrawFn, unique_id: str) -> Patient:
    last_visit = draw(st.dates(min_value=date(1980, 1, 1), max_value=date(2050, 12, 31)))
    services = draw(
        st.lists(
            st.sampled_from(list(DEFAULT_SERVICE_VALUES) + ["custom_care", "  Wound Care  ", ""]),
            max_size=6,
        )
    )
    satisfaction = draw(
        st.one_of(
            st.none(),
            st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        )
    )
    area = draw(st.text(alphabet=SAFE_AREA_CHARS, min_size=1, max_size=40)).strip()
    assume(area != "")
    return Patient(
        id=unique_id,
        last_visit=last_visit,
        visit_count=draw(st.integers(min_value=0, max_value=10_000)),
        service_types=services,
        area=area,
        satisfaction=satisfaction,
        opted_in=draw(st.booleans()),
    )


@st.composite
def roster(draw: st.DrawFn) -> tuple[list[Patient], SegmentConfig]:
    config = draw(segment_configs())
    count = draw(st.integers(min_value=0, max_value=25))
    patients = [
        draw(patients_for(f"P-{index:04d}"))
        for index in range(count)
    ]
    return patients, config


@settings(max_examples=80, deadline=400)
@given(st.integers(min_value=-1_000_000, max_value=1_000_000))
def test_recency_component_in_open_unit_interval(days: int) -> None:
    value = recency_component(days)
    assert 0.0 < value <= 1.0
    assert math.isfinite(value)
    if days <= 0:
        assert value == 1.0


@settings(max_examples=60, deadline=400)
@given(
    st.integers(min_value=-1_000_000, max_value=1_000_000),
    st.integers(min_value=-1_000_000, max_value=1_000_000),
)
def test_recency_is_nonincreasing_for_nonnegative_gaps(left: int, right: int) -> None:
    lo, hi = sorted((max(left, 0), max(right, 0)))
    assert recency_component(lo) >= recency_component(hi)


@settings(max_examples=80, deadline=400)
@given(st.integers(min_value=-10_000, max_value=10**9))
def test_frequency_component_in_unit_interval(visits: int) -> None:
    value = frequency_component(visits)
    assert 0.0 <= value <= 1.0
    if visits <= 0:
        assert value == 0.0
    if visits >= 12:
        assert value == 1.0


@settings(max_examples=80, deadline=400)
@given(st.lists(st.text(max_size=20), max_size=12))
def test_service_value_is_known_or_fallback(services: list[str]) -> None:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in services:
        item = raw.strip().lower().replace(" ", "_")
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    value = service_value(cleaned)
    if not cleaned:
        assert value == EMPTY_SERVICE_VALUE
    else:
        expected = max(DEFAULT_SERVICE_VALUES.get(item, UNKNOWN_SERVICE_VALUE) for item in cleaned)
        assert value == expected


@settings(max_examples=80, deadline=400)
@given(roster())
def test_classify_matches_documented_rules(data: tuple[list[Patient], SegmentConfig]) -> None:
    patients, config = data
    for patient in patients:
        elapsed = days_since(patient, config.as_of)
        assert elapsed == (config.as_of - patient.last_visit).days
        segment = classify(patient, config)
        if patient.visit_count <= config.new_max_visits and elapsed <= config.active_days:
            assert segment is Segment.NEW
        elif elapsed <= config.active_days:
            assert segment is Segment.ACTIVE
        elif (
            patient.visit_count >= config.min_regular_visits
            and elapsed <= config.lapse_days
        ):
            assert segment is Segment.LAPSING
        else:
            assert segment is Segment.CHURNED


@settings(max_examples=80, deadline=400)
@given(roster())
def test_score_parts_are_finite_and_weighted(data: tuple[list[Patient], SegmentConfig]) -> None:
    patients, config = data
    for patient in patients:
        recency, frequency, value, total = score_parts(patient, config)
        assert 0.0 < recency <= 1.0
        assert 0.0 <= frequency <= 1.0
        assert math.isfinite(value)
        expected = round(
            config.recency_weight * recency
            + config.frequency_weight * frequency
            + config.value_weight * value,
            4,
        )
        assert total == expected
        assert math.isfinite(total)


@settings(max_examples=60, deadline=800)
@given(roster())
def test_plan_consent_and_count_invariants(data: tuple[list[Patient], SegmentConfig]) -> None:
    patients, config = data
    plan = build_plan(patients, config)
    assert plan.counts["total"] == len(patients)
    assert plan.counts["opted_in"] == sum(1 for patient in patients if consented(patient))
    assert plan.counts["excluded_from_outreach"] == len(patients) - plan.counts["opted_in"]
    listed = [pid for ids in plan.segments.values() for pid in ids]
    assert sorted(listed) == sorted(patient.id for patient in patients)
    opted_out = {patient.id for patient in patients if not consented(patient)}
    outreach = {row.patient_id for row in plan.reactivation} | {
        row.patient_id for row in plan.referrals
    }
    assert outreach.isdisjoint(opted_out)
    assert plan.excluded_from_outreach == [
        patient.id for patient in patients if not consented(patient)
    ]
    assert plan.counts["reactivation"] == len(plan.reactivation)
    assert plan.counts["referrals"] == len(plan.referrals)
    scores = [row.score for row in plan.reactivation]
    assert scores == sorted(scores, reverse=True)
    for target in plan.reactivation:
        assert classify(
            next(p for p in patients if p.id == target.patient_id), config
        ) in (Segment.LAPSING, Segment.CHURNED)
    for candidate in plan.referrals:
        source = next(p for p in patients if p.id == candidate.patient_id)
        assert referral_eligible(source, classify(source, config), config)


@settings(max_examples=50, deadline=400)
@given(roster())
def test_rank_and_referral_lists_are_opted_in_only(
    data: tuple[list[Patient], SegmentConfig],
) -> None:
    patients, config = data
    ranked = rank_reactivation(patients, config)
    referrals = select_referrals(patients, config)
    by_id = {patient.id: patient for patient in patients}
    for row in ranked:
        assert consented(by_id[row.patient_id])
    for row in referrals:
        assert consented(by_id[row.patient_id])
        assert row.satisfaction >= config.satisfaction_min


@settings(max_examples=60, deadline=400)
@given(st.text(max_size=200))
def test_draft_is_safe_detects_known_phrases(body: str) -> None:
    lowered = body.lower()
    unsafe = any(phrase in lowered for phrase in UNSAFE_PHRASES)
    assert draft_is_safe(body) is (not unsafe)


@settings(max_examples=40, deadline=400)
@given(st.text(alphabet=SAFE_AREA_CHARS, min_size=1, max_size=30).filter(lambda s: s.strip()))
def test_template_body_includes_area(area: str) -> None:
    patient = Patient(
        id="P-T",
        last_visit=AS_OF - timedelta(days=40),
        visit_count=5,
        service_types=["nursing"],
        area=area.strip(),
        opted_in=True,
    )
    text = template_body(OutreachKind.REACTIVATION, Segment.LAPSING, patient)
    assert patient.area in text
    assert "guaranteed" not in text.lower()


@settings(
    max_examples=40,
    deadline=800,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(roster())
def test_intake_roundtrip_preserves_patients(
    tmp_path: Path, data: tuple[list[Patient], SegmentConfig]
) -> None:
    patients, _config = data
    assume(len(patients) >= 1)
    payload = {
        "as_of": "2026-08-22",
        "patients": [
            {
                "id": patient.id,
                "last_visit": patient.last_visit.isoformat(),
                "visit_count": patient.visit_count,
                "service_types": list(patient.service_types),
                "area": patient.area,
                "satisfaction": patient.satisfaction,
                "opted_in": patient.opted_in,
            }
            for patient in patients
        ],
    }
    path = tmp_path / "roundtrip.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded, as_of = load_intake(path)
    assert as_of == date(2026, 8, 22)
    assert [row.id for row in loaded] == [row.id for row in patients]
    assert [row.opted_in for row in loaded] == [row.opted_in for row in patients]
    assert [row.visit_count for row in loaded] == [row.visit_count for row in patients]
