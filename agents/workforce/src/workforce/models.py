"""Pydantic models for providers, demand, flags, and the workforce plan."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TimeBlock(str, Enum):
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"


class CoverageStatus(str, Enum):
    UNDERSTAFFED = "understaffed"
    OVERSTAFFED = "overstaffed"
    COVERED = "covered"


class ComplianceStatus(str, Enum):
    EXPIRED = "expired"
    EXPIRING_SOON = "expiring_soon"


class WellbeingKind(str, Enum):
    BURNOUT_CONSECUTIVE_DAYS = "burnout_consecutive_days"
    BURNOUT_HOURS_OVER_CAP = "burnout_hours_over_cap"
    BURNOUT_INSUFFICIENT_REST = "burnout_insufficient_rest"
    RETENTION_LOW_UTILIZATION = "retention_low_utilization"


class Severity(str, Enum):
    WARNING = "warning"
    HIGH = "high"


class ActionKind(str, Enum):
    FILL_GAP = "fill_gap"
    CUT_HOURS = "cut_hours"
    RENEW_CREDENTIAL = "renew_credential"
    OFFER_HOURS = "offer_hours"


class MessageKind(str, Enum):
    SHIFT_OFFER = "shift_offer"
    CREDENTIAL_REMINDER = "credential_reminder"


BLOCK_HOURS: dict[TimeBlock, float] = {
    TimeBlock.MORNING: 4.0,
    TimeBlock.AFTERNOON: 4.0,
    TimeBlock.EVENING: 4.0,
}

BLOCK_CLOCK: dict[TimeBlock, tuple[int, int]] = {
    TimeBlock.MORNING: (8, 12),
    TimeBlock.AFTERNOON: (12, 16),
    TimeBlock.EVENING: (16, 20),
}

BLOCK_ORDER: dict[TimeBlock, int] = {
    TimeBlock.MORNING: 0,
    TimeBlock.AFTERNOON: 1,
    TimeBlock.EVENING: 2,
}

# Fictional Ridgeport demo district. Same map as the dispatch prototype.
AREA_NAMES: dict[str, str] = {
    "999001": "Ridgeport Central (synthetic)",
    "999002": "Ridgeport East (synthetic)",
    "999003": "Ridgeport West (synthetic)",
    "999004": "Ridgeport North (synthetic)",
    "999005": "Ridgeport South (synthetic)",
    "999006": "Ridgeport Northeast (synthetic)",
    "999007": "Ridgeport Southeast (synthetic)",
    "999008": "Ridgeport Northwest (synthetic)",
}


class Credential(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(min_length=1)
    expires_on: date
    issuer: str = "Synthetic licensing board"


class WorkedShift(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: date
    area: str = Field(min_length=1)
    block: TimeBlock
    hours: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    start_hour: int | None = Field(default=None, ge=0, le=23)
    end_hour: int | None = Field(default=None, ge=1, le=24)

    @model_validator(mode="after")
    def fill_clock_and_hours(self) -> WorkedShift:
        start, end = BLOCK_CLOCK[self.block]
        if self.start_hour is None:
            self.start_hour = start
        if self.end_hour is None:
            self.end_hour = end
        if self.end_hour <= self.start_hour:
            raise ValueError("end_hour must be after start_hour")
        if self.hours is None:
            self.hours = float(self.end_hour - self.start_hour)
        return self


class ProposedShift(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_id: str = Field(min_length=1)
    date: date
    area: str = Field(min_length=1)
    block: TimeBlock
    hours: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    start_hour: int | None = Field(default=None, ge=0, le=23)
    end_hour: int | None = Field(default=None, ge=1, le=24)

    @model_validator(mode="after")
    def fill_clock_and_hours(self) -> ProposedShift:
        start, end = BLOCK_CLOCK[self.block]
        if self.start_hour is None:
            self.start_hour = start
        if self.end_hour is None:
            self.end_hour = end
        if self.end_hour <= self.start_hour:
            raise ValueError("end_hour must be after start_hour")
        if self.hours is None:
            self.hours = float(self.end_hour - self.start_hour)
        return self


class Provider(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    skills: list[str]
    credentials: list[Credential]
    contracted_hours_per_week: float = Field(ge=0, allow_inf_nan=False)
    home_area: str = Field(min_length=1)
    recent_shifts: list[WorkedShift] = Field(default_factory=list)
    notes: str = ""


class DemandBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: date
    area: str = Field(min_length=1)
    block: TimeBlock
    expected_visits: int = Field(ge=0)
    required_skill: str | None = None
    hours_per_visit: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class DemandForecast(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon_start: date
    horizon_end: date
    blocks: list[DemandBlock] = Field(default_factory=list)
    note: str = ""

    @model_validator(mode="after")
    def horizon_and_block_dates(self) -> DemandForecast:
        if self.horizon_end < self.horizon_start:
            raise ValueError("horizon_end must be on or after horizon_start")
        for item in self.blocks:
            if item.date < self.horizon_start or item.date > self.horizon_end:
                raise ValueError(
                    f"block {item.area} {item.date.isoformat()} {item.block.value} "
                    "falls outside the forecast horizon"
                )
        return self


class PlanningConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    as_of: date
    expiry_warning_days: int = Field(default=30, ge=0)
    weekly_hours_cap: float = Field(default=48.0, gt=0, allow_inf_nan=False)
    consecutive_days_cap: int = Field(default=6, ge=1)
    min_rest_hours: float = Field(default=11.0, ge=0, allow_inf_nan=False)
    low_utilization: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)
    hours_per_visit: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    lookback_days: int = Field(default=14, ge=1)


class WorkforceIntake(BaseModel):
    model_config = ConfigDict(extra="forbid")

    as_of: date
    providers: list[Provider]
    forecast: DemandForecast
    proposed_shifts: list[ProposedShift] = Field(default_factory=list)
    expiry_warning_days: int = Field(default=30, ge=0)
    weekly_hours_cap: float = Field(default=48.0, gt=0, allow_inf_nan=False)
    consecutive_days_cap: int = Field(default=6, ge=1)
    min_rest_hours: float = Field(default=11.0, ge=0, allow_inf_nan=False)
    low_utilization: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)
    hours_per_visit: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    lookback_days: int = Field(default=14, ge=1)
    note: str = ""

    def planning_config(self) -> PlanningConfig:
        return PlanningConfig(
            as_of=self.as_of,
            expiry_warning_days=self.expiry_warning_days,
            weekly_hours_cap=self.weekly_hours_cap,
            consecutive_days_cap=self.consecutive_days_cap,
            min_rest_hours=self.min_rest_hours,
            low_utilization=self.low_utilization,
            hours_per_visit=self.hours_per_visit,
            lookback_days=self.lookback_days,
        )


class CoverageGap(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area: str
    date: date
    block: TimeBlock
    demand_visits: int
    demand_hours: float
    available_hours: float
    gap_hours: float
    status: CoverageStatus
    eligible_provider_ids: list[str] = Field(default_factory=list)
    reason: str


class ComplianceFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_id: str
    provider_name: str
    credential_kind: str
    expires_on: date
    status: ComplianceStatus
    days_until_expiry: int
    scheduled_beyond_expiry: bool
    reason: str


class WellbeingFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_id: str
    provider_name: str
    kind: WellbeingKind
    severity: Severity
    metric: float
    threshold: float
    reason: str


class SuggestedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ActionKind
    summary: str
    provider_id: str | None = None
    area: str | None = None
    requires_ops_confirm: bool = True


class DraftMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: MessageKind
    provider_id: str
    provider_name: str
    body: str
    source: str
    model: str | None = None
    needs_ops_confirm: bool = True


class WorkforcePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_at: datetime
    as_of: date
    coverage: list[CoverageGap] = Field(default_factory=list)
    compliance: list[ComplianceFlag] = Field(default_factory=list)
    wellbeing: list[WellbeingFlag] = Field(default_factory=list)
    suggested_actions: list[SuggestedAction] = Field(default_factory=list)
    draft_messages: list[DraftMessage] = Field(default_factory=list)
    summary: str
    explanation_source: str
    model: str | None = None
    needs_ops_confirmation: bool = True

    def to_summary(self) -> str:
        return format_plan(self)


def area_label(area: str) -> str:
    name = AREA_NAMES.get(area)
    if name:
        return f"{area} {name}"
    return area


def format_plan(plan: WorkforcePlan) -> str:
    """Readable multi-line summary for an ops coordinator."""
    lines: list[str] = [
        f"Workforce plan as of {plan.as_of.isoformat()}",
        "Ops confirmation required. No roster is committed. No message is sent.",
        "",
    ]

    lines.append("Coverage")
    if not plan.coverage:
        lines.append("  none")
    else:
        for gap in plan.coverage:
            if gap.gap_hours > 0:
                sign = "short"
            elif gap.gap_hours < 0:
                sign = "slack"
            else:
                sign = "even"
            delta = abs(gap.gap_hours)
            lines.append(
                f"  {area_label(gap.area)} {gap.date.isoformat()} {gap.block.value}: "
                f"{gap.status.value}  {delta:.1f}h {sign} "
                f"(demand {gap.demand_hours:.1f}, available {gap.available_hours:.1f})"
            )
            lines.append(f"    {gap.reason}")

    lines.append("")
    lines.append("Compliance")
    if not plan.compliance:
        lines.append("  none")
    else:
        for flag in plan.compliance:
            extra = ""
            if flag.scheduled_beyond_expiry:
                extra = "; scheduled after expiry"
            lines.append(
                f"  {flag.provider_name} ({flag.provider_id}): "
                f"{flag.credential_kind} {flag.status.value} on "
                f"{flag.expires_on.isoformat()} ({flag.days_until_expiry} days)"
                f"{extra}"
            )

    lines.append("")
    lines.append("Wellbeing")
    if not plan.wellbeing:
        lines.append("  none")
    else:
        for flag in plan.wellbeing:
            lines.append(
                f"  {flag.provider_name} ({flag.provider_id}): "
                f"{flag.kind.value} [{flag.severity.value}] "
                f"metric {flag.metric} threshold {flag.threshold}"
            )

    lines.append("")
    lines.append("Suggested actions")
    if not plan.suggested_actions:
        lines.append("  none")
    else:
        for action in plan.suggested_actions:
            lines.append(f"  - {action.kind.value}: {action.summary}")

    if plan.draft_messages:
        lines.append("")
        lines.append("Draft messages (do not send until ops confirms)")
        for message in plan.draft_messages:
            lines.append(
                f"  [{message.kind.value} -> {message.provider_name}]"
            )
            lines.append(f"    {message.body}")

    lines.append("")
    lines.append(
        f"Explanation ({plan.explanation_source}"
        + (f", {plan.model}" if plan.model else "")
        + "):"
    )
    lines.append(plan.summary)
    return "\n".join(lines)
