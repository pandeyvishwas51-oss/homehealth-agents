"""Property tests for scoring, intervals, and matching."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from hypothesis import assume, given, settings, strategies as st

from dispatch.matching import (
    AREA_COORDS,
    MAX_LOAD,
    availability_score,
    distance_km,
    load_score,
    longest_minutes,
    match_request,
    merge_intervals,
    proximity_score,
    score_weights,
    total_overlap_minutes,
    windows_overlap,
)
from dispatch.models import (
    KNOWN_SERVICES,
    SERVICE_SPECS,
    Priority,
    TimeWindow,
    requirements_for,
)
from tests.conftest import cred, make_provider, make_request


finite_km = st.floats(
    min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False
)
nonneg_km = st.floats(
    min_value=0.0, max_value=10_000.0, allow_nan=False, allow_infinity=False
)
loads = st.integers(min_value=-20, max_value=50)


@given(nonneg_km)
@settings(max_examples=80, deadline=200)
def test_proximity_score_stays_in_unit_interval(distance):
    value = proximity_score(distance)
    assert 0.0 <= value <= 1.0


@given(nonneg_km, nonneg_km)
@settings(max_examples=80, deadline=200)
def test_proximity_score_is_nonincreasing(left, right):
    low, high = (left, right) if left <= right else (right, left)
    assert proximity_score(low) >= proximity_score(high) - 1e-12


@given(finite_km)
@settings(max_examples=40, deadline=200)
def test_negative_distance_is_full_proximity(distance):
    if distance <= 0:
        assert proximity_score(distance) == 1.0


@given(loads)
@settings(max_examples=80, deadline=200)
def test_load_score_stays_in_unit_interval(current_load):
    value = load_score(current_load)
    assert 0.0 <= value <= 1.0
    if current_load <= 0:
        assert value == 1.0
    if current_load >= MAX_LOAD:
        assert value == 0.0


@given(st.sampled_from(list(Priority)))
@settings(max_examples=20, deadline=200)
def test_weights_sum_to_one_for_every_priority(priority):
    values = score_weights(priority)
    assert values.keys() == {
        "skill_coverage",
        "proximity",
        "availability",
        "credentials",
        "load",
    }
    assert pytest.approx(sum(values.values()), abs=1e-12) == 1.0
    assert all(item > 0 for item in values.values())


def _window_at(start_min: int, duration_min: int) -> TimeWindow:
    start = datetime(2026, 8, 24, 0, 0) + timedelta(minutes=start_min)
    end = start + timedelta(minutes=duration_min)
    return TimeWindow(start=start, end=end)


starts = st.integers(min_value=0, max_value=20 * 60)
durations = st.integers(min_value=1, max_value=180)


@st.composite
def window_lists(draw):
    count = draw(st.integers(min_value=0, max_value=8))
    rows = []
    for _ in range(count):
        rows.append(_window_at(draw(starts), draw(durations)))
    return rows


@given(window_lists())
@settings(max_examples=60, deadline=400)
def test_merge_intervals_sorted_and_disjoint(windows):
    merged = merge_intervals(windows)
    for item in merged:
        assert item.end > item.start
    for left, right in zip(merged, merged[1:]):
        assert left.start <= right.start
        assert left.end < right.start


@given(starts, durations, starts, durations)
@settings(max_examples=80, deadline=200)
def test_windows_overlap_is_symmetric(a0, ad, b0, bd):
    left = _window_at(a0, ad)
    right = _window_at(b0, bd)
    assert windows_overlap(left, right) == windows_overlap(right, left)
    assert windows_overlap(left, left) is True


@given(
    st.floats(min_value=0, max_value=500, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0, max_value=500, allow_nan=False, allow_infinity=False),
    st.integers(min_value=1, max_value=240),
)
@settings(max_examples=80, deadline=200)
def test_availability_score_bounds(overlap, window_minutes, duration):
    value = availability_score(overlap, window_minutes, duration)
    assert 0.0 <= value <= 1.0
    if overlap < duration:
        assert value == 0.0


areas = st.sampled_from(list(AREA_COORDS) + ["000000", "", "999999"])


@given(areas, areas)
@settings(max_examples=60, deadline=200)
def test_distance_km_symmetric_and_nonnegative(left, right):
    value = distance_km(left, right)
    assert value >= 0
    assert distance_km(right, left) == pytest.approx(value)
    if left in AREA_COORDS and left == right:
        assert value == 0.0


@given(
    st.lists(
        st.sampled_from(sorted(KNOWN_SERVICES)),
        min_size=0,
        max_size=6,
        unique=True,
    )
)
@settings(max_examples=40, deadline=200)
def test_requirements_for_known_services_are_stable(services):
    skills, credentials = requirements_for(services)
    assert len(skills) == len(set(skills))
    assert len(credentials) == len(set(credentials))
    expected_skills = set()
    expected_creds = set()
    for service in services:
        expected_skills.update(SERVICE_SPECS[service].skills)
        expected_creds.update(SERVICE_SPECS[service].credentials)
    assert set(skills) == expected_skills
    assert set(credentials) == expected_creds


priorities = st.sampled_from(["routine", "urgent", "stat"])
pincodes = st.sampled_from(list(AREA_COORDS))


@given(
    st.integers(min_value=1, max_value=6),
    priorities,
    pincodes,
    st.integers(min_value=0, max_value=8),
)
@settings(max_examples=40, deadline=1500)
def test_match_request_invariants(n_providers, priority, area, extra_load):
    assume(n_providers >= 1)
    providers = []
    for index in range(n_providers):
        skills = ["nursing"] if index % 2 == 0 else ["xray"]
        credentials = (
            [cred("rn_license")] if "nursing" in skills else [cred("xray_license")]
        )
        providers.append(
            make_provider(
                id=f"p{index}",
                name=f"P{index}",
                skills=skills,
                home_area=area if index == 0 else "999006",
                credentials=credentials,
                current_load=extra_load if index else 0,
            )
        )
    request = make_request(
        services=["injection"] if n_providers == 1 else ["injection", "x-ray"],
        priority=priority,
        area=area,
    )
    result = match_request(request, providers)
    assert len(result.candidates) == len(providers)
    cand_ids = [row.provider_id for row in result.candidates]
    assert sorted(cand_ids) == sorted(p.id for p in providers)
    if result.recommended is not None:
        member_ids = {m.provider_id for m in result.recommended.members}
        assert member_ids <= {p.id for p in providers}
        assert result.recommended.score == result.recommended.score  # not NaN
        for member in result.recommended.members:
            assert member.assigned_services
    if result.recommended is not None:
        roster_ids = {p.id for p in providers}
        for member in result.recommended.members:
            assert member.provider_id in roster_ids


@given(starts, durations)
@settings(max_examples=40, deadline=200)
def test_total_overlap_with_self_is_window_length(start_min, duration_min):
    visit = _window_at(start_min, duration_min)
    assert total_overlap_minutes([visit], visit) == duration_min
    assert longest_minutes([visit]) == duration_min
