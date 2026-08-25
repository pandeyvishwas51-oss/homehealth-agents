"""Pydantic models for visit intake, review flags, and unsigned drafts."""

from __future__ import annotations

import math
from datetime import datetime
from enum import Enum
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_NON_FINITE_STRINGS = frozenset(
    {"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
)


class ServiceSpec(NamedTuple):
    required: tuple[str, ...]
    label: str


# Field paths checked by structure.py after intake. Base identity fields
# (id, patient_ref, service, provider_role, notes) are required on Visit.
SERVICE_SPECS: dict[str, ServiceSpec] = {
    "injection": ServiceSpec(
        required=("medications", "vitals.heart_rate_bpm", "vitals.systolic_mmhg"),
        label="injection",
    ),
    "infusion": ServiceSpec(
        required=(
            "medications",
            "vitals.heart_rate_bpm",
            "vitals.systolic_mmhg",
            "vitals.temperature_f",
        ),
        label="infusion",
    ),
    "wound_care": ServiceSpec(
        required=("wound_site", "vitals.temperature_f"),
        label="wound care",
    ),
    "blood_draw": ServiceSpec(
        required=("specimens",),
        label="blood draw",
    ),
    "vitals": ServiceSpec(
        required=(
            "vitals.temperature_f",
            "vitals.systolic_mmhg",
            "vitals.diastolic_mmhg",
            "vitals.heart_rate_bpm",
        ),
        label="vitals check",
    ),
    "skilled_nursing": ServiceSpec(
        required=(
            "vitals.temperature_f",
            "vitals.systolic_mmhg",
            "vitals.heart_rate_bpm",
        ),
        label="skilled nursing",
    ),
}

KNOWN_SERVICES = frozenset(SERVICE_SPECS)

UNSIGNED = "unsigned"


class FlagCode(str, Enum):
    MISSING_REQUIRED = "missing_required"
    OUT_OF_RANGE = "out_of_range"


class Vitals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature_f: float | None = None
    systolic_mmhg: int | None = None
    diastolic_mmhg: int | None = None
    heart_rate_bpm: int | None = None
    respiratory_rate: int | None = None
    spo2_percent: float | None = None
    blood_glucose_mgdl: float | None = None

    @field_validator("*", mode="before")
    @classmethod
    def reject_bool_and_nonfinite(cls, value):
        if value is None:
            return value
        if isinstance(value, bool):
            raise ValueError("vital values cannot be boolean")
        if isinstance(value, str) and value.strip().lower() in _NON_FINITE_STRINGS:
            raise ValueError("vital values must be finite numbers")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("vital values must be finite numbers")
        return value

    @field_validator("temperature_f", "spo2_percent", "blood_glucose_mgdl")
    @classmethod
    def finite_floats(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("vital values must be finite numbers")
        return value

    def recorded_fields(self) -> list[str]:
        names: list[str] = []
        for name in self.__class__.model_fields:
            if getattr(self, name) is not None:
                names.append(name)
        return names

    def format_line(self) -> str:
        parts: list[str] = []
        if self.systolic_mmhg is not None and self.diastolic_mmhg is not None:
            parts.append(f"BP {self.systolic_mmhg}/{self.diastolic_mmhg}")
        elif self.systolic_mmhg is not None:
            parts.append(f"systolic {self.systolic_mmhg} mmHg")
        elif self.diastolic_mmhg is not None:
            parts.append(f"diastolic {self.diastolic_mmhg} mmHg")
        if self.heart_rate_bpm is not None:
            parts.append(f"HR {self.heart_rate_bpm}")
        if self.temperature_f is not None:
            parts.append(f"temp {self.temperature_f:g} F")
        if self.spo2_percent is not None:
            parts.append(f"SpO2 {self.spo2_percent:g}%")
        if self.respiratory_rate is not None:
            parts.append(f"RR {self.respiratory_rate}")
        if self.blood_glucose_mgdl is not None:
            parts.append(f"glucose {self.blood_glucose_mgdl:g} mg/dL")
        return ", ".join(parts) if parts else "not recorded"


class MedicationGiven(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    dose: str = Field(min_length=1)
    route: str = "unspecified"
    site: str | None = None
    time: str | None = None

    @field_validator("name", "dose")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("route")
    @classmethod
    def route_or_unspecified(cls, value: str) -> str:
        stripped = value.strip()
        return stripped or "unspecified"

    @field_validator("site", "time")
    @classmethod
    def blank_optional_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    def format_line(self) -> str:
        bits = [self.name, self.dose, self.route]
        if self.site:
            bits.append(self.site)
        if self.time:
            bits.append(self.time)
        return " ".join(bits)


class Visit(BaseModel):
    """Intake for one home visit. Patient refs are synthetic labels only."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    patient_ref: str = Field(min_length=1)
    service: str
    provider_role: str = Field(min_length=1)
    notes: str = Field(min_length=1)
    visit_at: datetime | None = None
    vitals: Vitals | None = None
    medications: list[MedicationGiven] = Field(default_factory=list)
    wound_site: str | None = None
    specimens: list[str] = Field(default_factory=list)
    follow_up_hint: str | None = None

    @field_validator("id", "provider_role")
    @classmethod
    def identity_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("patient_ref")
    @classmethod
    def synthetic_patient_label(cls, value: str) -> str:
        if not value.startswith("Patient-"):
            raise ValueError(
                "patient_ref must be a synthetic label starting with 'Patient-'"
            )
        suffix = value[len("Patient-") :]
        if not suffix.strip():
            raise ValueError("patient_ref needs a label after 'Patient-'")
        return value

    @field_validator("service")
    @classmethod
    def known_service(cls, value: str) -> str:
        if value not in KNOWN_SERVICES:
            raise ValueError(
                f"unknown service {value!r}. known: {sorted(KNOWN_SERVICES)}"
            )
        return value

    @field_validator("notes")
    @classmethod
    def notes_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("notes must not be blank")
        return value

    @field_validator("wound_site", "follow_up_hint")
    @classmethod
    def optional_text_strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("specimens", mode="before")
    @classmethod
    def drop_blank_specimens(cls, value):
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("specimens must be a list")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("specimens must be strings")
            stripped = item.strip()
            if stripped:
                cleaned.append(stripped)
        return cleaned


class ReviewFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    field: str
    message: str
    value: str | None = None
    expected: str | None = None
    action: str = "clinician_review"


class FollowUp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    needed: bool = False
    items: list[str] = Field(default_factory=list)
    source: str = "template"

    @field_validator("items", mode="before")
    @classmethod
    def drop_blank_items(cls, value):
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("follow-up items must be a list")
        cleaned: list[str] = []
        for item in value:
            if not isinstance(item, str):
                continue
            stripped = item.strip()
            if stripped:
                cleaned.append(stripped)
        return cleaned

    @model_validator(mode="after")
    def items_imply_needed(self) -> FollowUp:
        self.needed = bool(self.items)
        return self


class VisitRecord(BaseModel):
    """Unsigned draft. Not a valid record until a clinician signs it."""

    model_config = ConfigDict(extra="forbid")

    visit_id: str
    patient_ref: str
    service: str
    provider_role: str
    visit_at: datetime | None = None
    status: str = UNSIGNED
    what_was_done: str
    observations: str
    vitals: Vitals
    medications: list[MedicationGiven] = Field(default_factory=list)
    wound_site: str | None = None
    specimens: list[str] = Field(default_factory=list)
    follow_up: FollowUp
    check_in_draft: str
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    filled_from_notes: list[str] = Field(default_factory=list)
    draft_source: str
    model: str | None = None
    clinician_signoff_required: bool = True

    @model_validator(mode="after")
    def force_unsigned(self) -> VisitRecord:
        self.status = UNSIGNED
        self.clinician_signoff_required = True
        return self

    def to_summary(self) -> str:
        return format_record(self)


def required_fields_for(service: str) -> tuple[str, ...]:
    spec = SERVICE_SPECS.get(service)
    if spec is None:
        raise ValueError(
            f"unknown service {service!r}. known: {sorted(KNOWN_SERVICES)}"
        )
    return spec.required


def service_label(service: str) -> str:
    spec = SERVICE_SPECS.get(service)
    return spec.label if spec else service


def format_record(record: VisitRecord) -> str:
    """Readable multi-line draft for a clinician to review."""
    when = (
        record.visit_at.strftime("%Y-%m-%d %H:%M")
        if record.visit_at is not None
        else "not set"
    )
    lines: list[str] = [
        f"Visit record draft {record.visit_id}",
        "Status: unsigned. Not a valid medical record until a licensed "
        "clinician reviews and signs.",
        "",
        f"Patient: {record.patient_ref}",
        f"Service: {service_label(record.service)}",
        f"Provider role: {record.provider_role}",
        f"Visit at: {when}",
        "",
        "What was done:",
        record.what_was_done,
        "",
        "Observations:",
        record.observations,
        "",
        f"Vitals: {record.vitals.format_line()}",
    ]
    if record.filled_from_notes:
        lines.append(
            "Parsed from notes: " + ", ".join(record.filled_from_notes)
        )
    if record.medications:
        lines.append("")
        lines.append("Medications recorded:")
        for med in record.medications:
            lines.append(f"  - {med.format_line()}")
    if record.wound_site:
        lines.append(f"Wound site: {record.wound_site}")
    if record.specimens:
        lines.append("Specimens: " + ", ".join(record.specimens))

    lines.append("")
    lines.append("Follow-up (draft):")
    if record.follow_up.needed:
        for item in record.follow_up.items:
            lines.append(f"  - {item}")
    else:
        lines.append("  No automated follow-up items. Clinician decides next steps.")

    lines.append("")
    lines.append("Check-in message (draft, not sent):")
    lines.append(record.check_in_draft)

    lines.append("")
    if record.review_flags:
        lines.append("Review flags:")
        for flag in record.review_flags:
            extra = ""
            if flag.value:
                extra = f" value={flag.value}"
            if flag.expected:
                extra += f" expected={flag.expected}"
            lines.append(f"  - {flag.code} [{flag.field}]{extra}: {flag.message}")
    else:
        lines.append("Review flags: none")

    source = record.draft_source
    if record.model:
        source = f"{record.draft_source}, {record.model}"
    lines.append("")
    lines.append(f"Draft source: {source}")
    lines.append("Clinician sign-off required: yes. Nothing was sent.")
    return "\n".join(lines)
