"""Data models for the growth planning prototype."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Segment(str, Enum):
    ACTIVE = "active"
    LAPSING = "lapsing"
    CHURNED = "churned"
    NEW = "new"


class OutreachKind(str, Enum):
    REACTIVATION = "reactivation"
    REFERRAL = "referral"


class Patient(BaseModel):
    """One synthetic patient record used for planning.

    `id` is a reference code, not a medical record number from a live system.
    """

    id: str = Field(min_length=1)
    last_visit: date
    visit_count: int = Field(ge=0)
    service_types: list[str] = Field(default_factory=list)
    area: str = Field(min_length=1)
    satisfaction: float | None = Field(default=None, ge=1.0, le=5.0)
    opted_in: bool

    @field_validator("id", "area")
    @classmethod
    def _strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    @field_validator("visit_count", mode="before")
    @classmethod
    def _reject_bool_visits(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("visit_count must be an integer, not a boolean")
        return value

    @field_validator("satisfaction", mode="before")
    @classmethod
    def _reject_bool_satisfaction(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("satisfaction must be a number, not a boolean")
        return value

    @field_validator("service_types")
    @classmethod
    def _normalize_services(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            item = raw.strip().lower().replace(" ", "_")
            if item and item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned


class ReactivationTarget(BaseModel):
    patient_id: str
    segment: Segment
    score: float
    days_since_visit: int
    visit_count: int
    service_types: list[str]
    area: str
    reasons: list[str]


class ReferralCandidate(BaseModel):
    patient_id: str
    days_since_visit: int
    visit_count: int
    satisfaction: float
    service_types: list[str]
    area: str
    reasons: list[str]


class DraftedMessage(BaseModel):
    patient_id: str
    kind: OutreachKind
    body: str
    source: Literal["llm", "template"]
    model: str
    stop_reason: str
    reason: str


class GrowthPlan(BaseModel):
    as_of: date
    generated_at: datetime
    windows: dict[str, int | float]
    counts: dict[str, int]
    segments: dict[str, list[str]]
    reactivation: list[ReactivationTarget]
    referrals: list[ReferralCandidate]
    drafts: list[DraftedMessage] = Field(default_factory=list)
    excluded_from_outreach: list[str] = Field(default_factory=list)
    notes: list[str] = Field(
        default_factory=lambda: [
            "Prototype only. Not a production system.",
            "Drafts are not sent. A person on the team reviews and sends every message.",
            "Outreach lists include only patients with opted_in=true.",
        ]
    )
