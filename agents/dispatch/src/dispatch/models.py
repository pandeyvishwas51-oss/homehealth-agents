"""Pydantic models for visit intake, providers, and dispatch plans."""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def as_naive_utc(moment: datetime) -> datetime:
    """Drop tzinfo after converting aware datetimes to UTC so comparisons never mix."""
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(timezone.utc).replace(tzinfo=None)


class Priority(str, Enum):
    ROUTINE = "routine"
    URGENT = "urgent"
    STAT = "stat"


class ServiceSpec(NamedTuple):
    skills: tuple[str, ...]
    credentials: tuple[str, ...]


SERVICE_SPECS: dict[str, ServiceSpec] = {
    "injection": ServiceSpec(skills=("nursing",), credentials=("rn_license",)),
    "x-ray": ServiceSpec(skills=("xray",), credentials=("xray_license",)),
    "infusion": ServiceSpec(
        skills=("nursing", "infusion"),
        credentials=("rn_license", "infusion_cert"),
    ),
    "wound_care": ServiceSpec(skills=("nursing",), credentials=("rn_license",)),
    "blood_draw": ServiceSpec(
        skills=("phlebotomy",), credentials=("phlebotomy_cert",)
    ),
    "vitals": ServiceSpec(skills=("nursing",), credentials=("rn_license",)),
}

KNOWN_SERVICES = frozenset(SERVICE_SPECS)


class TimeWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: datetime
    end: datetime

    @model_validator(mode="after")
    def end_after_start(self) -> TimeWindow:
        start = as_naive_utc(self.start)
        end = as_naive_utc(self.end)
        if end <= start:
            raise ValueError("window end must be after start")
        self.start = start
        self.end = end
        return self

    def minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60.0


class Credential(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(min_length=1)
    expires_on: date
    issuer: str = "Synthetic licensing board"


class Booking(BaseModel):
    model_config = ConfigDict(extra="forbid")

    visit_id: str = Field(min_length=1)
    window: TimeWindow


class Provider(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    skills: list[str]
    home_area: str = Field(min_length=1)
    current_area: str | None = None
    availability: list[TimeWindow]
    credentials: list[Credential]
    current_load: int = Field(default=0, ge=0)
    bookings: list[Booking] = Field(default_factory=list)
    notes: str = ""

    def active_area(self) -> str:
        return self.current_area or self.home_area


class VisitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    patient_label: str = Field(min_length=1)
    area: str = Field(min_length=1)
    services: list[str]
    window: TimeWindow
    priority: Priority = Priority.ROUTINE
    duration_minutes: int = Field(default=45, gt=0)
    special_instructions: str = ""

    @field_validator("services")
    @classmethod
    def services_known_and_nonempty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("at least one service is required")
        unknown = [item for item in value if item not in KNOWN_SERVICES]
        if unknown:
            raise ValueError(
                f"unknown services: {unknown}. known: {sorted(KNOWN_SERVICES)}"
            )
        return value

    @model_validator(mode="after")
    def duration_fits_window(self) -> VisitRequest:
        if self.duration_minutes > self.window.minutes():
            raise ValueError("duration_minutes exceeds the visit window")
        return self


class ScoreBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skill_coverage: float
    proximity: float
    availability: float
    credentials: float
    load: float
    total: float


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_id: str
    provider_name: str
    score: float
    breakdown: ScoreBreakdown
    eligible: bool
    reject_reasons: list[str] = Field(default_factory=list)
    covered_skills: list[str] = Field(default_factory=list)
    covered_services: list[str] = Field(default_factory=list)
    overlap_minutes: int = 0
    distance_km: float = 0.0
    current_load: int = 0


class TeamMember(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_id: str
    provider_name: str
    role_skills: list[str]
    assigned_services: list[str]
    score: float
    overlap_minutes: int
    distance_km: float
    current_load: int


class ConflictFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    provider_id: str | None = None


class DispatchPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    recommended: list[TeamMember]
    recommended_score: float = 0.0
    alternatives: list[Candidate] = Field(default_factory=list)
    explanation: str
    special_instructions: str = ""
    conflicts: list[ConflictFlag] = Field(default_factory=list)
    close_call: bool = False
    close_call_with: str | None = None
    explanation_source: str
    model: str | None = None
    needs_ops_confirmation: bool = True

    def to_summary(self) -> str:
        return format_plan(self)


def requirements_for(services: list[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Union of skills and credentials required by the listed services."""
    if services is None:
        raise ValueError("services is required")
    unknown = [item for item in services if item not in SERVICE_SPECS]
    if unknown:
        raise ValueError(
            f"unknown services: {unknown}. known: {sorted(KNOWN_SERVICES)}"
        )
    skills: list[str] = []
    credentials: list[str] = []
    seen_skills: set[str] = set()
    seen_credentials: set[str] = set()
    for service in services:
        spec = SERVICE_SPECS[service]
        for skill in spec.skills:
            if skill not in seen_skills:
                seen_skills.add(skill)
                skills.append(skill)
        for credential in spec.credentials:
            if credential not in seen_credentials:
                seen_credentials.add(credential)
                credentials.append(credential)
    return tuple(skills), tuple(credentials)


def format_plan(plan: DispatchPlan) -> str:
    """Readable multi-line summary for an ops coordinator."""
    lines: list[str] = [
        f"Dispatch plan for {plan.request_id}",
        "Ops confirmation required. Not assigned.",
        "",
    ]
    if plan.recommended:
        if len(plan.recommended) == 1:
            lines.append(f"Recommended, score {plan.recommended_score:.4f}:")
        else:
            lines.append(
                f"Recommended team ({len(plan.recommended)}), score {plan.recommended_score:.4f}:"
            )
        for index, member in enumerate(plan.recommended, start=1):
            roles = ", ".join(member.assigned_services) or ", ".join(member.role_skills)
            lines.append(
                f"  {index}. {member.provider_name} ({member.provider_id})"
                f"  score {member.score:.4f}  role {roles}"
            )
            lines.append(
                f"     {member.distance_km:.1f} km  overlap {member.overlap_minutes} min"
                f"  load {member.current_load}"
            )
    else:
        lines.append("Recommended: none. No eligible provider or team.")

    if plan.close_call:
        lines.append("")
        lines.append(
            f"Close call: yes"
            + (f" (next: {plan.close_call_with})" if plan.close_call_with else "")
        )

    if plan.alternatives:
        lines.append("")
        lines.append("Ranked alternatives:")
        for index, candidate in enumerate(plan.alternatives, start=1):
            status = "eligible" if candidate.eligible else "rejected"
            reason = ""
            if candidate.reject_reasons:
                reason = f"  ({'; '.join(candidate.reject_reasons)})"
            lines.append(
                f"  {index}. {candidate.provider_name} ({candidate.provider_id})"
                f"  {candidate.score:.4f}  {status}{reason}"
            )

    if plan.conflicts:
        lines.append("")
        lines.append("Conflict flags:")
        for flag in plan.conflicts:
            who = f" [{flag.provider_id}]" if flag.provider_id else ""
            lines.append(f"  - {flag.code}{who}: {flag.message}")

    if plan.special_instructions:
        lines.append("")
        lines.append(f"Special instructions: {plan.special_instructions}")

    lines.append("")
    lines.append(f"Explanation ({plan.explanation_source}"
                 + (f", {plan.model}" if plan.model else "")
                 + "):")
    lines.append(plan.explanation)
    return "\n".join(lines)
