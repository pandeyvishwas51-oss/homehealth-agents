"""Deterministic coverage, compliance, and wellbeing rules.

No network. No model. Every threshold is a PlanningConfig field so tests
can pin it.

Coverage: for each forecast cell, available hours are the sum of remaining
weekly contracted hours (capped at the block length) of providers whose
home area matches, who have the required skill if one is set, and who have
no expired credential on that date. Hours are potential supply, not an
assigned roster.

Compliance: flag a credential that is already expired on as_of, or that
expires within expiry_warning_days. scheduled_beyond_expiry is true when
any recent or proposed shift falls after the expiry date.

Wellbeing:
  consecutive days with any hours >= consecutive_days_cap
  hours in the as_of ISO week > weekly_hours_cap
  overnight rest between shifts < min_rest_hours
  lookback hours / contracted lookback hours < low_utilization
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Sequence

from workforce.models import (
    BLOCK_HOURS,
    BLOCK_ORDER,
    ActionKind,
    ComplianceFlag,
    ComplianceStatus,
    CoverageGap,
    CoverageStatus,
    DemandBlock,
    DemandForecast,
    PlanningConfig,
    ProposedShift,
    Provider,
    Severity,
    SuggestedAction,
    TimeBlock,
    WellbeingFlag,
    WellbeingKind,
    WorkedShift,
)


@dataclass(frozen=True)
class ShiftView:
    provider_id: str
    date: date
    area: str
    block: TimeBlock
    hours: float
    start_hour: int
    end_hour: int


@dataclass
class PlanningResult:
    """Output of plan_workforce, before any LLM wording."""

    coverage: list[CoverageGap]
    compliance: list[ComplianceFlag]
    wellbeing: list[WellbeingFlag]
    suggested_actions: list[SuggestedAction]
    config: PlanningConfig
    providers: list[Provider]
    forecast: DemandForecast


def iso_week_key(day: date) -> tuple[int, int]:
    iso = day.isocalendar()
    return iso.year, iso.week


def demand_hours(block: DemandBlock, config: PlanningConfig) -> float:
    rate = (
        block.hours_per_visit
        if block.hours_per_visit is not None
        else config.hours_per_visit
    )
    value = block.expected_visits * rate
    if not math.isfinite(value):
        raise ValueError("demand hours must be a finite number")
    return round(value, 2)


def coverage_status(gap_hours: float) -> CoverageStatus:
    if gap_hours > 0:
        return CoverageStatus.UNDERSTAFFED
    if gap_hours < 0:
        return CoverageStatus.OVERSTAFFED
    return CoverageStatus.COVERED


def shift_from_worked(provider_id: str, shift: WorkedShift) -> ShiftView:
    return ShiftView(
        provider_id=provider_id,
        date=shift.date,
        area=shift.area,
        block=shift.block,
        hours=float(shift.hours),
        start_hour=int(shift.start_hour),
        end_hour=int(shift.end_hour),
    )


def shift_from_proposed(shift: ProposedShift) -> ShiftView:
    return ShiftView(
        provider_id=shift.provider_id,
        date=shift.date,
        area=shift.area,
        block=shift.block,
        hours=float(shift.hours),
        start_hour=int(shift.start_hour),
        end_hour=int(shift.end_hour),
    )


def combine_shifts(
    provider: Provider, proposed: Sequence[ProposedShift]
) -> list[ShiftView]:
    views = [shift_from_worked(provider.id, item) for item in provider.recent_shifts]
    for item in proposed:
        if item.provider_id == provider.id:
            views.append(shift_from_proposed(item))
    views.sort(key=lambda item: (item.date, item.start_hour, item.end_hour))
    return views


def remaining_weekly_hours(
    provider: Provider, on_date: date, shifts: Sequence[ShiftView]
) -> float:
    year, week = iso_week_key(on_date)
    used = sum(
        item.hours for item in shifts if iso_week_key(item.date) == (year, week)
    )
    return round(max(0.0, provider.contracted_hours_per_week - used), 2)


def expired_kinds(provider: Provider, on_date: date) -> list[str]:
    kinds: list[str] = []
    seen: set[str] = set()
    for credential in provider.credentials:
        if credential.expires_on < on_date and credential.kind not in seen:
            seen.add(credential.kind)
            kinds.append(credential.kind)
    return kinds


def eligibility_reasons(
    provider: Provider, block: DemandBlock, on_date: date
) -> list[str]:
    reasons: list[str] = []
    if provider.home_area != block.area:
        reasons.append("home area mismatch")
    if block.required_skill and block.required_skill not in provider.skills:
        reasons.append(f"missing skill {block.required_skill}")
    expired = expired_kinds(provider, on_date)
    if expired:
        reasons.append("expired credential: " + ", ".join(expired))
    return reasons


def available_hours_for_block(
    provider: Provider,
    block: DemandBlock,
    shifts: Sequence[ShiftView],
) -> float:
    if eligibility_reasons(provider, block, block.date):
        return 0.0
    remaining = remaining_weekly_hours(provider, block.date, shifts)
    cap = BLOCK_HOURS[block.block]
    return round(min(cap, remaining), 2)


def consecutive_streak(days: Sequence[date]) -> int:
    unique = sorted(set(days))
    if not unique:
        return 0
    best = 1
    current = 1
    for prev, nxt in zip(unique, unique[1:]):
        if (nxt - prev).days == 1:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


def overnight_rest_hours(prev: ShiftView, nxt: ShiftView) -> float | None:
    if nxt.date <= prev.date:
        return None
    end = datetime.combine(prev.date, datetime.min.time()) + timedelta(
        hours=prev.end_hour
    )
    start = datetime.combine(nxt.date, datetime.min.time()) + timedelta(
        hours=nxt.start_hour
    )
    return (start - end).total_seconds() / 3600.0


def lookback_hours(
    shifts: Sequence[ShiftView], as_of: date, lookback_days: int
) -> float:
    try:
        start = as_of - timedelta(days=lookback_days - 1)
    except OverflowError:
        start = date.min
    return round(
        sum(item.hours for item in shifts if start <= item.date <= as_of), 2
    )


def utilization(
    provider: Provider,
    shifts: Sequence[ShiftView],
    as_of: date,
    lookback_days: int,
) -> float | None:
    if provider.contracted_hours_per_week <= 0:
        return None
    expected = provider.contracted_hours_per_week * (lookback_days / 7.0)
    worked = lookback_hours(shifts, as_of, lookback_days)
    return worked / expected


def week_hours(shifts: Sequence[ShiftView], as_of: date) -> float:
    key = iso_week_key(as_of)
    return round(sum(item.hours for item in shifts if iso_week_key(item.date) == key), 2)


def severity_for(
    kind: WellbeingKind, metric: float, threshold: float
) -> Severity:
    if kind is WellbeingKind.BURNOUT_CONSECUTIVE_DAYS and metric >= threshold + 1:
        return Severity.HIGH
    if kind is WellbeingKind.BURNOUT_HOURS_OVER_CAP and metric >= threshold + 8:
        return Severity.HIGH
    if kind is WellbeingKind.BURNOUT_INSUFFICIENT_REST and metric <= max(
        0.0, threshold - 3
    ):
        return Severity.HIGH
    if kind is WellbeingKind.RETENTION_LOW_UTILIZATION and metric < threshold / 2:
        return Severity.HIGH
    return Severity.WARNING


def _provider_map(providers: Sequence[Provider]) -> dict[str, Provider]:
    ids = [provider.id for provider in providers]
    if len(ids) != len(set(ids)):
        raise ValueError("provider ids must be unique")
    return {provider.id: provider for provider in providers}


def _validate_proposed(
    providers: Sequence[Provider], proposed: Sequence[ProposedShift]
) -> None:
    known = {provider.id for provider in providers}
    unknown = sorted(
        {item.provider_id for item in proposed if item.provider_id not in known}
    )
    if unknown:
        raise ValueError(
            "proposed_shifts reference unknown providers: " + ", ".join(unknown)
        )


def _validate_forecast(forecast: DemandForecast) -> None:
    keys = [(item.area, item.date, item.block) for item in forecast.blocks]
    if len(keys) != len(set(keys)):
        raise ValueError("forecast has duplicate area/date/block rows")


def assess_coverage(
    providers: Sequence[Provider],
    forecast: DemandForecast,
    config: PlanningConfig,
    proposed: Sequence[ProposedShift],
) -> list[CoverageGap]:
    gaps: list[CoverageGap] = []
    shifts_by_id = {
        provider.id: combine_shifts(provider, proposed) for provider in providers
    }
    for block in forecast.blocks:
        contributions: list[tuple[Provider, float]] = []
        for provider in providers:
            hours = available_hours_for_block(
                provider, block, shifts_by_id[provider.id]
            )
            if hours > 0:
                contributions.append((provider, hours))
        available = round(sum(hours for _, hours in contributions), 2)
        demand = demand_hours(block, config)
        gap = round(demand - available, 2)
        status = coverage_status(gap)
        names = ", ".join(person.name for person, _ in contributions) or "none"
        if status is CoverageStatus.UNDERSTAFFED:
            reason = (
                f"{demand:.1f} demand hours, {available:.1f} available from {names}"
            )
        elif status is CoverageStatus.OVERSTAFFED:
            reason = (
                f"{available:.1f} available hours vs {demand:.1f} demand; "
                f"eligible: {names}"
            )
        else:
            reason = f"demand {demand:.1f} matches available {available:.1f} ({names})"
        gaps.append(
            CoverageGap(
                area=block.area,
                date=block.date,
                block=block.block,
                demand_visits=block.expected_visits,
                demand_hours=demand,
                available_hours=available,
                gap_hours=gap,
                status=status,
                eligible_provider_ids=[person.id for person, _ in contributions],
                reason=reason,
            )
        )
    gaps.sort(key=lambda item: (item.date, item.area, BLOCK_ORDER[item.block]))
    return gaps


def assess_compliance(
    providers: Sequence[Provider],
    config: PlanningConfig,
    proposed: Sequence[ProposedShift],
) -> list[ComplianceFlag]:
    flags: list[ComplianceFlag] = []
    as_of = config.as_of
    for provider in providers:
        shifts = combine_shifts(provider, proposed)
        for credential in provider.credentials:
            days = (credential.expires_on - as_of).days
            if days < 0:
                status = ComplianceStatus.EXPIRED
            elif days <= config.expiry_warning_days:
                status = ComplianceStatus.EXPIRING_SOON
            else:
                continue
            beyond = any(item.date > credential.expires_on for item in shifts)
            if status is ComplianceStatus.EXPIRED:
                reason = (
                    f"{credential.kind} expired on {credential.expires_on.isoformat()} "
                    f"({abs(days)} days ago)"
                )
            else:
                reason = (
                    f"{credential.kind} expires on {credential.expires_on.isoformat()} "
                    f"({days} days)"
                )
            if beyond:
                reason += "; at least one shift is dated after expiry"
            flags.append(
                ComplianceFlag(
                    provider_id=provider.id,
                    provider_name=provider.name,
                    credential_kind=credential.kind,
                    expires_on=credential.expires_on,
                    status=status,
                    days_until_expiry=days,
                    scheduled_beyond_expiry=beyond,
                    reason=reason,
                )
            )
    flags.sort(key=lambda item: (item.days_until_expiry, item.provider_id, item.credential_kind))
    return flags


def assess_wellbeing(
    providers: Sequence[Provider],
    config: PlanningConfig,
    proposed: Sequence[ProposedShift],
) -> list[WellbeingFlag]:
    flags: list[WellbeingFlag] = []
    for provider in providers:
        shifts = combine_shifts(provider, proposed)
        streak = consecutive_streak([item.date for item in shifts if item.hours > 0])
        if streak >= config.consecutive_days_cap:
            flags.append(
                WellbeingFlag(
                    provider_id=provider.id,
                    provider_name=provider.name,
                    kind=WellbeingKind.BURNOUT_CONSECUTIVE_DAYS,
                    severity=severity_for(
                        WellbeingKind.BURNOUT_CONSECUTIVE_DAYS,
                        float(streak),
                        float(config.consecutive_days_cap),
                    ),
                    metric=float(streak),
                    threshold=float(config.consecutive_days_cap),
                    reason=(
                        f"{streak} consecutive days worked "
                        f"(cap {config.consecutive_days_cap})"
                    ),
                )
            )

        hours = week_hours(shifts, config.as_of)
        if hours > config.weekly_hours_cap:
            flags.append(
                WellbeingFlag(
                    provider_id=provider.id,
                    provider_name=provider.name,
                    kind=WellbeingKind.BURNOUT_HOURS_OVER_CAP,
                    severity=severity_for(
                        WellbeingKind.BURNOUT_HOURS_OVER_CAP,
                        hours,
                        config.weekly_hours_cap,
                    ),
                    metric=hours,
                    threshold=config.weekly_hours_cap,
                    reason=(
                        f"{hours:.1f} hours in the week of {config.as_of.isoformat()} "
                        f"(cap {config.weekly_hours_cap:.1f})"
                    ),
                )
            )

        rest_hits: list[float] = []
        for prev, nxt in zip(shifts, shifts[1:]):
            rest = overnight_rest_hours(prev, nxt)
            if rest is None:
                continue
            if rest < config.min_rest_hours:
                rest_hits.append(rest)
        if rest_hits:
            shortest = min(rest_hits)
            flags.append(
                WellbeingFlag(
                    provider_id=provider.id,
                    provider_name=provider.name,
                    kind=WellbeingKind.BURNOUT_INSUFFICIENT_REST,
                    severity=severity_for(
                        WellbeingKind.BURNOUT_INSUFFICIENT_REST,
                        shortest,
                        config.min_rest_hours,
                    ),
                    metric=round(shortest, 2),
                    threshold=config.min_rest_hours,
                    reason=(
                        f"{shortest:.1f} hours overnight rest "
                        f"(minimum {config.min_rest_hours:.1f})"
                    ),
                )
            )

        util = utilization(
            provider, shifts, config.as_of, config.lookback_days
        )
        if expired_kinds(provider, config.as_of):
            util = None
        if util is not None and util < config.low_utilization:
            flags.append(
                WellbeingFlag(
                    provider_id=provider.id,
                    provider_name=provider.name,
                    kind=WellbeingKind.RETENTION_LOW_UTILIZATION,
                    severity=severity_for(
                        WellbeingKind.RETENTION_LOW_UTILIZATION,
                        util,
                        config.low_utilization,
                    ),
                    metric=round(util, 4),
                    threshold=config.low_utilization,
                    reason=(
                        f"utilization {util:.0%} over {config.lookback_days} days "
                        f"(floor {config.low_utilization:.0%})"
                    ),
                )
            )

    rank = {Severity.HIGH: 0, Severity.WARNING: 1}
    flags.sort(
        key=lambda item: (rank[item.severity], item.provider_id, item.kind.value)
    )
    return flags


def suggest_actions(
    coverage: Sequence[CoverageGap],
    compliance: Sequence[ComplianceFlag],
    wellbeing: Sequence[WellbeingFlag],
) -> list[SuggestedAction]:
    actions: list[SuggestedAction] = []
    underused = [
        flag
        for flag in wellbeing
        if flag.kind is WellbeingKind.RETENTION_LOW_UTILIZATION
    ]
    understaffed = [
        gap for gap in coverage if gap.status is CoverageStatus.UNDERSTAFFED
    ]
    extra = ""
    if underused:
        names = ", ".join(flag.provider_name for flag in underused)
        extra = f" Underused staff who could take more hours: {names}."
    for gap in understaffed:
        actions.append(
            SuggestedAction(
                kind=ActionKind.FILL_GAP,
                area=gap.area,
                summary=(
                    f"{gap.area} {gap.date.isoformat()} {gap.block.value} is short "
                    f"{gap.gap_hours:.1f} hours ({gap.demand_hours:.1f} demand, "
                    f"{gap.available_hours:.1f} available).{extra}"
                ),
            )
        )

    seen_cred: set[tuple[str, str]] = set()
    for flag in compliance:
        key = (flag.provider_id, flag.credential_kind)
        if key in seen_cred:
            continue
        seen_cred.add(key)
        verb = "expired" if flag.status is ComplianceStatus.EXPIRED else "expires"
        beyond = (
            " Block visits dated after expiry."
            if flag.scheduled_beyond_expiry
            else ""
        )
        actions.append(
            SuggestedAction(
                kind=ActionKind.RENEW_CREDENTIAL,
                provider_id=flag.provider_id,
                summary=(
                    f"Start renewal for {flag.provider_name} {flag.credential_kind} "
                    f"({verb} {flag.expires_on.isoformat()}).{beyond}"
                ),
            )
        )

    burnout_groups: dict[str, list[WellbeingFlag]] = {}
    for flag in wellbeing:
        if flag.kind.value.startswith("burnout"):
            burnout_groups.setdefault(flag.provider_id, []).append(flag)
    for provider_id, group in burnout_groups.items():
        bits = "; ".join(item.reason for item in group)
        actions.append(
            SuggestedAction(
                kind=ActionKind.CUT_HOURS,
                provider_id=provider_id,
                summary=f"Reduce load for {group[0].provider_name}: {bits}",
            )
        )

    largest_gap = None
    if understaffed:
        largest_gap = max(understaffed, key=lambda item: item.gap_hours)
    for flag in underused:
        if largest_gap is not None:
            summary = (
                f"Offer hours to {flag.provider_name} to help cover "
                f"{largest_gap.area} {largest_gap.date.isoformat()} "
                f"{largest_gap.block.value} ({largest_gap.gap_hours:.1f}h short)."
            )
            area = largest_gap.area
        else:
            summary = (
                f"Offer hours to {flag.provider_name} "
                f"(utilization {flag.metric:.0%} vs {flag.threshold:.0%} floor)."
            )
            area = None
        actions.append(
            SuggestedAction(
                kind=ActionKind.OFFER_HOURS,
                provider_id=flag.provider_id,
                area=area,
                summary=summary,
            )
        )
    return actions


def plan_workforce(
    providers: Sequence[Provider],
    forecast: DemandForecast,
    config: PlanningConfig,
    proposed: Sequence[ProposedShift] | None = None,
) -> PlanningResult:
    proposed_list = list(proposed or [])
    _provider_map(providers)
    _validate_proposed(providers, proposed_list)
    _validate_forecast(forecast)
    coverage = assess_coverage(providers, forecast, config, proposed_list)
    compliance = assess_compliance(providers, config, proposed_list)
    wellbeing = assess_wellbeing(providers, config, proposed_list)
    actions = suggest_actions(coverage, compliance, wellbeing)
    return PlanningResult(
        coverage=coverage,
        compliance=compliance,
        wellbeing=wellbeing,
        suggested_actions=actions,
        config=config,
        providers=list(providers),
        forecast=forecast,
    )
