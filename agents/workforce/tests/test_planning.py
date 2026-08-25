"""Full coverage for deterministic coverage, compliance, and wellbeing."""

from __future__ import annotations

from datetime import date

import pytest

from workforce.models import (
    ActionKind,
    ComplianceStatus,
    CoverageStatus,
    TimeBlock,
    WellbeingKind,
    WorkforceIntake,
)
from workforce.planning import (
    assess_compliance,
    assess_coverage,
    assess_wellbeing,
    available_hours_for_block,
    combine_shifts,
    consecutive_streak,
    coverage_status,
    demand_hours,
    eligibility_reasons,
    expired_kinds,
    iso_week_key,
    lookback_hours,
    overnight_rest_hours,
    plan_workforce,
    remaining_weekly_hours,
    severity_for,
    shift_from_worked,
    suggest_actions,
    utilization,
    week_hours,
)
from tests.conftest import (
    AS_OF,
    SAMPLES,
    cred,
    make_block,
    make_config,
    make_forecast,
    make_proposed,
    make_provider,
    make_shift,
)


def test_iso_week_key_saturday_is_week_34():
    assert iso_week_key(date(2026, 8, 22)) == (2026, 34)
    assert iso_week_key(date(2026, 8, 17)) == (2026, 34)
    assert iso_week_key(date(2026, 8, 24)) == (2026, 35)


def test_demand_hours_default_and_override():
    config = make_config(hours_per_visit=1.0)
    default_block = make_block(visits=10)
    assert demand_hours(default_block, config) == 10.0
    override = make_block(visits=10, hours_per_visit=1.5)
    assert demand_hours(override, config) == 15.0


def test_coverage_status_three_ways():
    assert coverage_status(2.0) is CoverageStatus.UNDERSTAFFED
    assert coverage_status(-3.0) is CoverageStatus.OVERSTAFFED
    assert coverage_status(0.0) is CoverageStatus.COVERED


def test_expired_kinds_skips_valid_and_dedupes():
    provider = make_provider(
        credentials=[
            cred("rn_license", "2026-08-01"),
            cred("rn_license", "2026-07-01"),
            cred("cpr", "2027-01-01"),
        ]
    )
    assert expired_kinds(provider, AS_OF) == ["rn_license"]
    assert expired_kinds(make_provider(), AS_OF) == []


def test_eligibility_home_skill_and_expired():
    block = make_block(area="999001", skill="nursing")
    ok = make_provider()
    assert eligibility_reasons(ok, block, date(2026, 8, 24)) == []

    other_area = make_provider(home_area="999002")
    assert "home area mismatch" in eligibility_reasons(other_area, block, date(2026, 8, 24))

    xray = make_provider(skills=["xray"])
    assert any("missing skill" in item for item in eligibility_reasons(xray, block, date(2026, 8, 24)))

    lapsed = make_provider(credentials=[cred("rn_license", "2026-08-01")])
    assert any("expired credential" in item for item in eligibility_reasons(lapsed, block, date(2026, 8, 24)))


def test_remaining_weekly_hours_and_available_cap():
    provider = make_provider(
        contracted_hours_per_week=8,
        recent_shifts=[make_shift(date(2026, 8, 17), hours=6, start_hour=8, end_hour=14)],
    )
    shifts = combine_shifts(provider, [])
    assert remaining_weekly_hours(provider, date(2026, 8, 22), shifts) == 2.0
    block = make_block(day=date(2026, 8, 22), visits=4)
    assert available_hours_for_block(provider, block, shifts) == 2.0


def test_available_hours_zero_when_ineligible_or_exhausted():
    block = make_block(day=date(2026, 8, 22), area="999002")
    provider = make_provider(home_area="999001")
    assert available_hours_for_block(provider, block, []) == 0.0

    tired = make_provider(
        contracted_hours_per_week=4,
        recent_shifts=[make_shift(date(2026, 8, 17), hours=4)],
    )
    same = make_block(day=date(2026, 8, 22))
    assert available_hours_for_block(tired, same, combine_shifts(tired, [])) == 0.0


def test_consecutive_streak_empty_gap_and_run():
    assert consecutive_streak([]) == 0
    assert consecutive_streak([date(2026, 8, 22)]) == 1
    assert consecutive_streak(
        [date(2026, 8, 10), date(2026, 8, 12), date(2026, 8, 13), date(2026, 8, 14)]
    ) == 3
    assert consecutive_streak(
        [date(2026, 8, 16), date(2026, 8, 17), date(2026, 8, 18)]
    ) == 3


def test_overnight_rest_same_day_is_none_and_end_hour_24():
    morning = shift_from_worked(
        "p", make_shift(date(2026, 8, 21), block="morning")
    )
    evening = shift_from_worked(
        "p", make_shift(date(2026, 8, 21), block="evening")
    )
    assert overnight_rest_hours(morning, evening) is None

    late = shift_from_worked(
        "p",
        make_shift(
            date(2026, 8, 21),
            block="evening",
            hours=8,
            start_hour=16,
            end_hour=24,
        ),
    )
    nxt = shift_from_worked(
        "p",
        make_shift(
            date(2026, 8, 22),
            block="morning",
            hours=4,
            start_hour=8,
            end_hour=12,
        ),
    )
    assert overnight_rest_hours(late, nxt) == 8.0


def test_overnight_rest_priya_pattern_is_ten_hours():
    prev = shift_from_worked(
        "p",
        make_shift(
            date(2026, 8, 21), block="evening", hours=4, start_hour=16, end_hour=20
        ),
    )
    nxt = shift_from_worked(
        "p",
        make_shift(
            date(2026, 8, 22), block="morning", hours=4, start_hour=6, end_hour=10
        ),
    )
    assert overnight_rest_hours(prev, nxt) == 10.0


def test_lookback_week_hours_and_utilization():
    provider = make_provider(
        contracted_hours_per_week=40,
        recent_shifts=[
            make_shift(date(2026, 8, 10), hours=4),
            make_shift(date(2026, 8, 22), hours=4),
            make_shift(date(2026, 8, 8), hours=4),
        ],
    )
    shifts = combine_shifts(provider, [])
    assert lookback_hours(shifts, AS_OF, 14) == 8.0
    assert week_hours(shifts, AS_OF) == 4.0
    util = utilization(provider, shifts, AS_OF, 14)
    assert util == pytest.approx(8.0 / 80.0)

    zero = make_provider(contracted_hours_per_week=0)
    assert utilization(zero, [], AS_OF, 14) is None


def test_severity_high_and_warning_branches():
    assert (
        severity_for(WellbeingKind.BURNOUT_CONSECUTIVE_DAYS, 7, 6).value == "high"
    )
    assert (
        severity_for(WellbeingKind.BURNOUT_CONSECUTIVE_DAYS, 6, 6).value
        == "warning"
    )
    assert severity_for(WellbeingKind.BURNOUT_HOURS_OVER_CAP, 56, 48).value == "high"
    assert (
        severity_for(WellbeingKind.BURNOUT_HOURS_OVER_CAP, 50, 48).value == "warning"
    )
    assert (
        severity_for(WellbeingKind.BURNOUT_INSUFFICIENT_REST, 8, 11).value == "high"
    )
    assert (
        severity_for(WellbeingKind.BURNOUT_INSUFFICIENT_REST, 10, 11).value
        == "warning"
    )
    assert (
        severity_for(WellbeingKind.RETENTION_LOW_UTILIZATION, 0.1, 0.4).value
        == "high"
    )
    assert (
        severity_for(WellbeingKind.RETENTION_LOW_UTILIZATION, 0.3, 0.4).value
        == "warning"
    )


def test_combine_shifts_includes_proposed_and_sorts():
    provider = make_provider(
        recent_shifts=[make_shift(date(2026, 8, 22), block="evening")]
    )
    proposed = [
        make_proposed(day=date(2026, 8, 20), block="morning"),
        make_proposed(provider_id="other", day=date(2026, 8, 21)),
    ]
    views = combine_shifts(provider, proposed)
    assert [item.date for item in views] == [date(2026, 8, 20), date(2026, 8, 22)]


def test_duplicate_provider_ids_rejected():
    with pytest.raises(ValueError, match="unique"):
        plan_workforce(
            [make_provider(), make_provider()],
            make_forecast(),
            make_config(),
        )


def test_unknown_proposed_provider_rejected():
    with pytest.raises(ValueError, match="unknown providers"):
        plan_workforce(
            [make_provider()],
            make_forecast(),
            make_config(),
            [make_proposed(provider_id="prov-ghost")],
        )


def test_duplicate_forecast_rows_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        plan_workforce(
            [make_provider()],
            make_forecast(make_block(), make_block()),
            make_config(),
        )


def test_coverage_under_over_covered_and_empty():
    nurse = make_provider(id="n1", name="Ann")
    under = assess_coverage(
        [nurse],
        make_forecast(make_block(visits=16)),
        make_config(),
        [],
    )
    assert under[0].status is CoverageStatus.UNDERSTAFFED
    assert under[0].gap_hours == 12.0
    assert under[0].eligible_provider_ids == ["n1"]

    slack = assess_coverage(
        [nurse],
        make_forecast(make_block(visits=1)),
        make_config(),
        [],
    )
    assert slack[0].status is CoverageStatus.OVERSTAFFED
    assert slack[0].gap_hours == -3.0

    even = assess_coverage(
        [nurse],
        make_forecast(make_block(visits=4)),
        make_config(),
        [],
    )
    assert even[0].status is CoverageStatus.COVERED
    assert even[0].gap_hours == 0.0

    empty = assess_coverage([], make_forecast(), make_config(), [])
    assert empty[0].available_hours == 0.0
    assert "none" in empty[0].reason

    from workforce.models import DemandForecast

    blank = DemandForecast(
        horizon_start=date(2026, 8, 24),
        horizon_end=date(2026, 8, 25),
        blocks=[],
    )
    assert assess_coverage([nurse], blank, make_config(), []) == []


def test_coverage_sorts_by_date_area_block():
    nurse_a = make_provider(id="a", home_area="999001")
    nurse_b = make_provider(id="b", home_area="999002")
    gaps = assess_coverage(
        [nurse_a, nurse_b],
        make_forecast(
            make_block(day=date(2026, 8, 25), area="999001", block="morning", visits=1),
            make_block(day=date(2026, 8, 24), area="999002", block="evening", visits=1),
            make_block(day=date(2026, 8, 24), area="999002", block="morning", visits=1),
        ),
        make_config(),
        [],
    )
    keys = [(g.date, g.area, g.block) for g in gaps]
    assert keys == [
        (date(2026, 8, 24), "999002", TimeBlock.MORNING),
        (date(2026, 8, 24), "999002", TimeBlock.EVENING),
        (date(2026, 8, 25), "999001", TimeBlock.MORNING),
    ]


def test_compliance_expired_expiring_valid_and_scheduled_beyond():
    valid = make_provider(id="ok", name="Ok")
    expiring = make_provider(
        id="soon",
        name="Soon",
        credentials=[cred("rn_license", "2026-09-10")],
    )
    expired = make_provider(
        id="late",
        name="Late",
        credentials=[cred("rn_license", "2026-08-01")],
        recent_shifts=[make_shift(date(2026, 8, 20))],
    )
    flags = assess_compliance([valid, expiring, expired], make_config(), [])
    by_id = {flag.provider_id: flag for flag in flags}
    assert "ok" not in by_id
    assert by_id["soon"].status is ComplianceStatus.EXPIRING_SOON
    assert by_id["soon"].days_until_expiry == 19
    assert by_id["soon"].scheduled_beyond_expiry is False
    assert by_id["late"].status is ComplianceStatus.EXPIRED
    assert by_id["late"].scheduled_beyond_expiry is True
    assert "after expiry" in by_id["late"].reason
    assert flags[0].provider_id == "late"


def test_compliance_expiring_without_beyond_uses_expires_wording():
    soon = make_provider(credentials=[cred("cpr", "2026-08-25")])
    flags = assess_compliance([soon], make_config(), [])
    assert flags[0].status is ComplianceStatus.EXPIRING_SOON
    assert "expires on" in flags[0].reason
    assert "after expiry" not in flags[0].reason


def test_expired_provider_skips_retention_flag():
    expired = make_provider(
        credentials=[cred("rn_license", "2026-08-01")],
        recent_shifts=[],
    )
    flags = assess_wellbeing([expired], make_config(), [])
    assert all(flag.kind is not WellbeingKind.RETENTION_LOW_UTILIZATION for flag in flags)


def test_wellbeing_no_flags_on_quiet_roster():
    flags = assess_wellbeing([make_provider()], make_config(), [])
    # empty recent shifts: utilization 0 < 0.4, so retention does fire
    kinds = {flag.kind for flag in flags}
    assert WellbeingKind.RETENTION_LOW_UTILIZATION in kinds
    assert WellbeingKind.BURNOUT_CONSECUTIVE_DAYS not in kinds


def test_wellbeing_consecutive_at_cap_is_warning():
    days = [date(2026, 8, 17) + __import__("datetime").timedelta(days=i) for i in range(6)]
    provider = make_provider(
        recent_shifts=[make_shift(day, hours=4) for day in days],
        contracted_hours_per_week=80,
    )
    flags = assess_wellbeing([provider], make_config(), [])
    consec = [f for f in flags if f.kind is WellbeingKind.BURNOUT_CONSECUTIVE_DAYS]
    assert len(consec) == 1
    assert consec[0].severity.value == "warning"
    assert consec[0].metric == 6


def test_wellbeing_hours_high_without_long_streak():
    # five days, 12 hours each = 60 this week, streak 5 < 6
    days = [date(2026, 8, 17) + __import__("datetime").timedelta(days=i) for i in range(5)]
    provider = make_provider(
        recent_shifts=[
            make_shift(day, hours=12, start_hour=8, end_hour=20) for day in days
        ],
        contracted_hours_per_week=80,
    )
    flags = assess_wellbeing([provider], make_config(), [])
    hours = [f for f in flags if f.kind is WellbeingKind.BURNOUT_HOURS_OVER_CAP]
    assert hours[0].metric == 60
    assert hours[0].severity.value == "high"


def test_wellbeing_rest_high_and_same_day_ignored():
    provider = make_provider(
        contracted_hours_per_week=80,
        recent_shifts=[
            make_shift(
                date(2026, 8, 21), block="evening", hours=4, start_hour=16, end_hour=20
            ),
            make_shift(
                date(2026, 8, 21), block="afternoon", hours=4, start_hour=12, end_hour=16
            ),
            make_shift(
                date(2026, 8, 22), block="morning", hours=4, start_hour=4, end_hour=8
            ),
        ],
    )
    flags = assess_wellbeing([provider], make_config(), [])
    rest = [f for f in flags if f.kind is WellbeingKind.BURNOUT_INSUFFICIENT_REST]
    assert rest[0].metric == 8.0
    assert rest[0].severity.value == "high"


def test_wellbeing_rest_warning_and_ok_rest_skipped():
    warning = make_provider(
        id="short",
        contracted_hours_per_week=80,
        recent_shifts=[
            make_shift(
                date(2026, 8, 21), block="evening", hours=4, start_hour=16, end_hour=20
            ),
            make_shift(
                date(2026, 8, 22), block="morning", hours=4, start_hour=6, end_hour=10
            ),
        ],
    )
    ok = make_provider(
        id="okrest",
        contracted_hours_per_week=80,
        recent_shifts=[
            make_shift(
                date(2026, 8, 21), block="evening", hours=4, start_hour=16, end_hour=20
            ),
            make_shift(
                date(2026, 8, 22), block="morning", hours=4, start_hour=8, end_hour=12
            ),
        ],
    )
    flags = assess_wellbeing([warning, ok], make_config(), [])
    rest = [f for f in flags if f.kind is WellbeingKind.BURNOUT_INSUFFICIENT_REST]
    assert len(rest) == 1
    assert rest[0].provider_id == "short"
    assert rest[0].severity.value == "warning"


def test_wellbeing_hours_equal_to_cap_not_flagged():
    days = [date(2026, 8, 17) + __import__("datetime").timedelta(days=i) for i in range(4)]
    provider = make_provider(
        contracted_hours_per_week=80,
        recent_shifts=[
            make_shift(day, hours=12, start_hour=8, end_hour=20) for day in days
        ],
    )
    flags = assess_wellbeing([provider], make_config(), [])
    assert all(f.kind is not WellbeingKind.BURNOUT_HOURS_OVER_CAP for f in flags)


def test_wellbeing_utilization_warning_not_high():
    # 24 hours / 80 expected = 0.3, floor 0.4, not under half
    provider = make_provider(
        recent_shifts=[
            make_shift(date(2026, 8, 10), hours=8, start_hour=8, end_hour=16),
            make_shift(date(2026, 8, 12), hours=8, start_hour=8, end_hour=16),
            make_shift(date(2026, 8, 14), hours=8, start_hour=8, end_hour=16),
        ]
    )
    flags = assess_wellbeing([provider], make_config(), [])
    util = [f for f in flags if f.kind is WellbeingKind.RETENTION_LOW_UTILIZATION]
    assert util[0].severity.value == "warning"


def test_suggest_actions_fill_renew_cut_offer():
    nurse = make_provider(
        id="n1",
        name="Ann",
        home_area="999001",
        recent_shifts=[
            make_shift(date(2026, 8, 10) + __import__("datetime").timedelta(days=i), hours=4)
            for i in (0, 1, 2, 3, 7, 8, 9, 10)
        ],
    )
    underused = make_provider(
        id="u1",
        name="Una",
        home_area="999003",
        recent_shifts=[make_shift(date(2026, 8, 12), area="999003", hours=4)],
    )
    expired = make_provider(
        id="e1",
        name="Eve",
        home_area="999005",
        credentials=[cred("rn_license", "2026-08-01")],
        recent_shifts=[make_shift(date(2026, 8, 20), area="999005")],
    )
    burnt = make_provider(
        id="b1",
        name="Bo",
        home_area="999004",
        contracted_hours_per_week=80,
        recent_shifts=[
            make_shift(date(2026, 8, 10), area="999004", hours=8, start_hour=8, end_hour=16),
            make_shift(date(2026, 8, 12), area="999004", hours=8, start_hour=8, end_hour=16),
        ]
        + [
            make_shift(
                date(2026, 8, 16) + __import__("datetime").timedelta(days=i),
                area="999004",
                hours=8,
                start_hour=8,
                end_hour=16,
            )
            for i in range(7)
        ],
    )
    result = plan_workforce(
        [nurse, underused, expired, burnt],
        make_forecast(
            make_block(area="999001", visits=16),
            make_block(area="999003", visits=1),
            make_block(area="999005", visits=4),
            make_block(area="999004", visits=4),
        ),
        make_config(),
    )
    kinds = [action.kind for action in result.suggested_actions]
    assert ActionKind.FILL_GAP in kinds
    assert ActionKind.RENEW_CREDENTIAL in kinds
    assert ActionKind.CUT_HOURS in kinds
    assert ActionKind.OFFER_HOURS in kinds
    fill = next(a for a in result.suggested_actions if a.kind is ActionKind.FILL_GAP)
    assert "Una" in fill.summary
    renew = next(a for a in result.suggested_actions if a.kind is ActionKind.RENEW_CREDENTIAL)
    assert "Block visits" in renew.summary
    offers = [a for a in result.suggested_actions if a.kind is ActionKind.OFFER_HOURS]
    assert {a.provider_id for a in offers} == {"u1"}
    assert offers[0].area == "999001"


def test_suggest_actions_offer_without_gap_and_renew_without_beyond():
    idle = make_provider(
        id="idle",
        name="Ida",
        recent_shifts=[make_shift(date(2026, 8, 12), hours=2)],
    )
    soon = make_provider(
        id="soon",
        name="Sam",
        home_area="999002",
        credentials=[cred("rn_license", "2026-09-10")],
    )
    extra = make_provider(id="extra", name="Ex", home_area="999001")
    result = plan_workforce(
        [idle, soon, extra],
        make_forecast(make_block(visits=1)),
        make_config(),
    )
    offer = next(a for a in result.suggested_actions if a.kind is ActionKind.OFFER_HOURS)
    assert "utilization" in offer.summary
    assert offer.area is None
    renew = next(a for a in result.suggested_actions if a.kind is ActionKind.RENEW_CREDENTIAL)
    assert "Block visits" not in renew.summary
    assert "expires" in renew.summary


def test_suggest_actions_duplicate_credential_kind_deduped():
    provider = make_provider(
        credentials=[
            cred("rn_license", "2026-08-01"),
            cred("rn_license", "2026-07-15"),
        ]
    )
    result = plan_workforce([provider], make_forecast(make_block(visits=0)), make_config())
    renewals = [
        a for a in result.suggested_actions if a.kind is ActionKind.RENEW_CREDENTIAL
    ]
    assert len(result.compliance) == 2
    assert len(renewals) == 1


def test_suggest_actions_fill_without_underused_has_no_extra_sentence():
    busy = make_provider(
        recent_shifts=[
            make_shift(date(2026, 8, 10) + __import__("datetime").timedelta(days=i), hours=4)
            for i in range(10)
        ]
    )
    result = plan_workforce(
        [busy],
        make_forecast(make_block(visits=16)),
        make_config(),
    )
    fill = next(a for a in result.suggested_actions if a.kind is ActionKind.FILL_GAP)
    assert "Underused" not in fill.summary
    assert not any(a.kind is ActionKind.OFFER_HOURS for a in result.suggested_actions)


def test_plan_workforce_accepts_none_proposed():
    result = plan_workforce([make_provider()], make_forecast(), make_config(), None)
    assert result.coverage
    assert result.config.as_of == AS_OF


def test_sample_input_hits_every_demo_flag(sample_intake: WorkforceIntake):
    result = plan_workforce(
        sample_intake.providers,
        sample_intake.forecast,
        sample_intake.planning_config(),
        sample_intake.proposed_shifts,
    )
    statuses = {gap.status for gap in result.coverage}
    assert CoverageStatus.UNDERSTAFFED in statuses
    assert CoverageStatus.OVERSTAFFED in statuses
    assert CoverageStatus.COVERED in statuses

    central = next(
        gap
        for gap in result.coverage
        if gap.area == "999001"
        and gap.date == date(2026, 8, 24)
        and gap.block is TimeBlock.MORNING
    )
    assert central.demand_hours == 16
    assert central.available_hours == 8
    assert central.gap_hours == 8

    south = next(
        gap
        for gap in result.coverage
        if gap.area == "999005" and gap.block is TimeBlock.MORNING
    )
    assert south.available_hours == 0
    assert south.status is CoverageStatus.UNDERSTAFFED

    west = next(
        gap
        for gap in result.coverage
        if gap.area == "999003" and gap.block is TimeBlock.MORNING
    )
    assert west.status is CoverageStatus.OVERSTAFFED

    east = next(
        gap
        for gap in result.coverage
        if gap.area == "999002" and gap.block is TimeBlock.MORNING
    )
    assert east.status is CoverageStatus.COVERED

    by_id = {flag.provider_id: flag for flag in result.compliance}
    assert by_id["prov-farid"].status is ComplianceStatus.EXPIRING_SOON
    assert by_id["prov-tara"].status is ComplianceStatus.EXPIRED
    assert by_id["prov-tara"].scheduled_beyond_expiry is True

    kinds = {(flag.provider_id, flag.kind) for flag in result.wellbeing}
    assert ("prov-vikram", WellbeingKind.BURNOUT_CONSECUTIVE_DAYS) in kinds
    assert ("prov-vikram", WellbeingKind.BURNOUT_HOURS_OVER_CAP) in kinds
    assert ("prov-priya", WellbeingKind.BURNOUT_INSUFFICIENT_REST) in kinds
    assert ("prov-leena", WellbeingKind.RETENTION_LOW_UTILIZATION) in kinds

    vikram_hours = next(
        flag
        for flag in result.wellbeing
        if flag.provider_id == "prov-vikram"
        and flag.kind is WellbeingKind.BURNOUT_HOURS_OVER_CAP
    )
    assert vikram_hours.metric == 51
    priya = next(
        flag
        for flag in result.wellbeing
        if flag.provider_id == "prov-priya"
        and flag.kind is WellbeingKind.BURNOUT_INSUFFICIENT_REST
    )
    assert priya.metric == 10


def test_sample_files_are_synthetic():
    text = (SAMPLES / "providers.json").read_text()
    assert "Invented" in text
    assert "Not real" in text
