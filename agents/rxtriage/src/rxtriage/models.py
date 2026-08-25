"""Strict schemas for extraction, catalog matching, and triage."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Route(str, Enum):
    ORAL = "oral"
    IV = "iv"
    IM = "im"
    SUBCUTANEOUS = "subcutaneous"
    UNKNOWN = "unknown"


class ImpliedService(str, Enum):
    INJECTION = "injection"
    INFUSION = "infusion"
    LAB_DRAW = "lab_draw"
    NONE = "none"


class Action(str, Enum):
    DELIVER_NOW = "deliver_now"
    NEEDS_DOCTOR_REVIEW = "needs_doctor_review"
    NOT_DELIVERABLE = "not_deliverable"


class RiskClass(str, Enum):
    LOW = "low"
    HIGH = "high"
    CONTROLLED = "controlled"
    UNKNOWN = "unknown"


class RxItem(BaseModel):
    """One structured line from a prescription."""

    medication_name: str
    strength: str | None = None
    route: Route = Route.UNKNOWN
    frequency: str | None = None
    implied_service: ImpliedService = ImpliedService.NONE
    confidence: float = Field(ge=0.0, le=1.0)
    raw_span: str | None = None
    notes: str | None = None

    @field_validator("medication_name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        return value.strip()

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_bool_confidence(cls, value: object) -> object:
        # bool is a subclass of int; True must not become 1.0.
        if isinstance(value, bool):
            raise ValueError("confidence must be a number between 0 and 1")
        return value


class ServiceMatch(BaseModel):
    """How an Rx item maps onto the home-service catalog."""

    service_id: str | None = None
    service_name: str | None = None
    catalog_matched: bool = False
    home_deliverable: bool = False
    requires_nurse: bool = False
    requires_doctor_signoff: bool = False
    risk_class: RiskClass = RiskClass.UNKNOWN
    constraints: list[str] = Field(default_factory=list)
    medication_known: bool = False
    medication_controlled: bool = False
    medication_high_risk: bool = False
    matched_medication: str | None = None


class TriageDecision(BaseModel):
    """Deterministic routing for one item. Never auto-approves clinical risk."""

    action: Action
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)
    item: RxItem
    match: ServiceMatch

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_bool_confidence(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("confidence must be a number between 0 and 1")
        return value


class ExtractResult(BaseModel):
    items: list[RxItem]
    model_used: str
    source_kind: Literal["text", "image", "demo"]
    degraded: bool = False
    refusal: bool = False
    raw_input: str = ""
    input_hash: str = ""


class TriageReport(BaseModel):
    """Full result for one prescription, plus a short readable summary."""

    input_hash: str
    model_used: str
    timestamp: datetime
    source_kind: Literal["text", "image", "demo"]
    decisions: list[TriageDecision]
    summary: str
    notices: list[str] = Field(default_factory=list)
    degraded: bool = False
    refusal: bool = False

    @property
    def deliver_now(self) -> list[TriageDecision]:
        return [d for d in self.decisions if d.action == Action.DELIVER_NOW]

    @property
    def needs_doctor_review(self) -> list[TriageDecision]:
        return [d for d in self.decisions if d.action == Action.NEEDS_DOCTOR_REVIEW]

    @property
    def not_deliverable(self) -> list[TriageDecision]:
        return [d for d in self.decisions if d.action == Action.NOT_DELIVERABLE]
