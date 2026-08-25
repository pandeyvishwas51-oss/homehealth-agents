"""Property-based tests for pure planning and wording helpers."""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import given, settings, strategies as st

from workforce.agent import parse_bundle
from workforce.models import (
    CoverageStatus,
    DemandBlock,
    DemandForecast,
    TimeBlock,
    WellbeingKind,
    area_label,
)
from workforce.planning import (
    consecutive_streak,
    coverage_status,
    demand_hours,
    eligibility_reasons,
    expired_kinds,
    iso_week_key,
    overnight_rest_hours,
    plan_workforce,
    remaining_weekly_hours,
    severity_for,
    shift_from_worked,
)
from tests.conftest import (
    make_block,
    make_config,
    make_forecast,
    make_provider,
    make_shift,
)

DEADLINE = 800
EXAMPLES = 60

DATES = st.dates(min_value=date(1990, 1, 1), max_value=date(2035, 12, 31))
FINITE = st.floats(allow_nan=False, allow_infinity=False, width=64)
AREAS = st.sampled_from(["999001", "999002", "999003", "999004"])
BLOCKS = st.sampled_from(["morning", "afternoon", "evening"])


def _independent_streak(days: list[date]) -> int:
    unique = set(days)
    best = 0
    for day in unique:
        if day - timedelta(days=1) in unique:
            continue
        run = 1
        nxt = day + timedelta(days=1)
        while nxt in unique:
            run += 1
            nxt += timedelta(days=1)
        if run > best:
            best = run
    return best


@given(st.lists(DATES, max_size=40))
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_consecutive_streak_matches_independent_scan(days):
    result = consecutive_streak(days)
    assert result == _independent_streak(days)
    assert 0 <= result <= len(set(days))


@given(st.integers(min_value=1, max_value=40), DATES)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_consecutive_range_streak_is_length(n, start):
    days = [start + timedelta(days=i) for i in range(n)]
    assert consecutive_streak(days) == n
    assert consecutive_streak(list(reversed(days))) == n
    assert consecutive_streak(days + days) == n


@given(FINITE)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_coverage_status_follows_sign(gap):
    status = coverage_status(gap)
    if gap > 0:
        assert status is CoverageStatus.UNDERSTAFFED
    elif gap < 0:
        assert status is CoverageStatus.OVERSTAFFED
    else:
        assert status is CoverageStatus.COVERED


@given(
    st.integers(min_value=0, max_value=10_000),
    st.floats(min_value=0.01, max_value=24, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_demand_hours_is_nonnegative_product(visits, rate):
    block = DemandBlock(
        date=date(2026, 8, 24),
        area="999001",
        block="morning",
        expected_visits=visits,
        hours_per_visit=rate,
    )
    value = demand_hours(block, make_config())
    assert value == round(visits * rate, 2)
    assert value >= 0


@given(DATES)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_iso_week_key_matches_stdlib(day):
    iso = day.isocalendar()
    assert iso_week_key(day) == (iso.year, iso.week)
    assert 1 <= iso.week <= 53


@given(st.text(max_size=200))
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_parse_bundle_splits_on_marker(text):
    summary, drafted = parse_bundle(text)
    assert isinstance(summary, str)
    assert summary == summary.strip()
    marker = "DRAFT MESSAGE:"
    if marker not in text:
        assert drafted is None
        assert summary == text.replace("SUMMARY:", "").strip()
    else:
        before, _, after = text.partition(marker)
        assert summary == before.replace("SUMMARY:", "").strip()
        assert drafted == (after.strip() or None)


@given(st.text(min_size=1, max_size=80))
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_area_label_keeps_code(area):
    label = area_label(area)
    assert label == area or label.startswith(area + " ")


@given(
    st.floats(min_value=0, max_value=80, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.01, max_value=40, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_remaining_weekly_hours_never_negative(contracted, used):
    day = date(2026, 8, 17)
    provider = make_provider(contracted_hours_per_week=contracted)
    shift = make_shift(day, hours=used, start_hour=8, end_hour=min(23, 8 + max(1, int(used))))
    remaining = remaining_weekly_hours(
        provider, date(2026, 8, 22), [shift_from_worked(provider.id, shift)]
    )
    assert remaining >= 0
    assert remaining == round(max(0.0, contracted - float(shift.hours)), 2)


@given(DATES, DATES)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_overnight_rest_none_unless_later_date(prev_day, nxt_day):
    prev = shift_from_worked("p", make_shift(prev_day, block="evening"))
    nxt = shift_from_worked("p", make_shift(nxt_day, block="morning"))
    rest = overnight_rest_hours(prev, nxt)
    if nxt_day <= prev_day:
        assert rest is None
    else:
        assert rest is not None
        expected = (
            (nxt_day - prev_day).days * 24 - prev.end_hour + nxt.start_hour
        )
        assert rest == expected


@given(
    st.lists(st.sampled_from(["nursing", "xray", "wound"]), unique=True, max_size=3),
    AREAS,
    st.sampled_from([None, "nursing", "xray"]),
    AREAS,
)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_eligibility_empty_iff_area_skill_and_valid_cred(skills, home, required, block_area):
    provider = make_provider(skills=skills, home_area=home)
    block = make_block(area=block_area, skill=required, visits=1)
    reasons = eligibility_reasons(provider, block, date(2026, 8, 24))
    ok_area = home == block_area
    ok_skill = not required or required in skills
    ok_cred = not expired_kinds(provider, date(2026, 8, 24))
    if ok_area and ok_skill and ok_cred:
        assert reasons == []
    else:
        assert reasons


@given(
    st.sampled_from(list(WellbeingKind)),
    st.floats(min_value=-10, max_value=200, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0, max_value=100, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=EXAMPLES, deadline=DEADLINE)
def test_severity_is_high_or_warning(kind, metric, threshold):
    severity = severity_for(kind, metric, threshold)
    assert severity.value in {"high", "warning"}


@st.composite
def valid_plan_inputs(draw):
    n = draw(st.integers(min_value=1, max_value=4))
    providers = []
    for i in range(n):
        providers.append(
            make_provider(
                id=f"prov-{i}",
                name=f"Name {i}",
                contracted_hours_per_week=draw(
                    st.floats(min_value=0, max_value=60, allow_nan=False, allow_infinity=False)
                ),
                home_area=draw(AREAS),
                skills=draw(
                    st.lists(
                        st.sampled_from(["nursing", "xray", "wound"]),
                        max_size=3,
                        unique=True,
                    )
                ),
            )
        )
    keys = draw(
        st.lists(
            st.tuples(AREAS, st.dates(min_value=date(2026, 8, 24), max_value=date(2026, 8, 27)), BLOCKS),
            max_size=5,
            unique=True,
        )
    )
    blocks = [
        make_block(
            day=day,
            area=area,
            block=block,
            visits=draw(st.integers(min_value=0, max_value=20)),
            skill=draw(st.sampled_from([None, "nursing", "xray"])),
        )
        for area, day, block in keys
    ]
    if blocks:
        forecast = make_forecast(*blocks)
    else:
        forecast = DemandForecast(
            horizon_start=date(2026, 8, 24),
            horizon_end=date(2026, 8, 27),
            blocks=[],
        )
    return providers, forecast


@given(valid_plan_inputs())
@settings(max_examples=40, deadline=1500)
def test_plan_workforce_gap_identity_and_lengths(inputs):
    providers, forecast = inputs
    result = plan_workforce(providers, forecast, make_config())
    assert len(result.coverage) == len(forecast.blocks)
    seen = set()
    for gap in result.coverage:
        key = (gap.area, gap.date, gap.block)
        assert key not in seen
        seen.add(key)
        assert gap.gap_hours == round(gap.demand_hours - gap.available_hours, 2)
        assert gap.status is coverage_status(gap.gap_hours)
        assert gap.available_hours >= 0
        assert gap.demand_hours >= 0
    ids = {flag.provider_id for flag in result.compliance}
    assert ids <= {provider.id for provider in providers}
