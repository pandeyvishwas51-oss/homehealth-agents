"""Deterministic visit structuring: parse, required fields, vital bands.

No network. No model. Flags are for clinician review. They are not a
diagnosis and they do not change a prescription.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from carenote.models import (
    SERVICE_SPECS,
    FlagCode,
    ReviewFlag,
    Visit,
    Vitals,
    required_fields_for,
)

# Inclusive bands. A value strictly below low or strictly above high is
# flagged for review. Override by passing a mapping into structure_visit.
DEFAULT_VITAL_BANDS: dict[str, tuple[float, float]] = {
    "temperature_f": (96.0, 100.4),
    "systolic_mmhg": (90.0, 140.0),
    "diastolic_mmhg": (60.0, 90.0),
    "heart_rate_bpm": (50.0, 100.0),
    "respiratory_rate": (12.0, 20.0),
    "spo2_percent": (92.0, 100.0),
    "blood_glucose_mgdl": (70.0, 180.0),
}

VITAL_UNITS: dict[str, str] = {
    "temperature_f": "F",
    "systolic_mmhg": "mmHg",
    "diastolic_mmhg": "mmHg",
    "heart_rate_bpm": "bpm",
    "respiratory_rate": "/min",
    "spo2_percent": "%",
    "blood_glucose_mgdl": "mg/dL",
}

VITAL_LABELS: dict[str, str] = {
    "temperature_f": "temperature",
    "systolic_mmhg": "systolic blood pressure",
    "diastolic_mmhg": "diastolic blood pressure",
    "heart_rate_bpm": "heart rate",
    "respiratory_rate": "respiratory rate",
    "spo2_percent": "oxygen saturation",
    "blood_glucose_mgdl": "blood glucose",
}

VITAL_FIELD_NAMES: tuple[str, ...] = tuple(DEFAULT_VITAL_BANDS)

# ASCII digits only so \d does not pull Unicode numerals that int() rejects
# on Python 3.11-3.13.
_RE_FLAGS = re.IGNORECASE | re.ASCII

# Last match wins so a later "today" reading replaces an earlier one.
_BP_RE = re.compile(
    r"\b(?:bp|b\.p\.|blood\s*pressure)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b"
    r"|\b(\d{2,3})\s*/\s*(\d{2,3})\s*mmhg\b",
    _RE_FLAGS,
)
_HR_RE = re.compile(
    r"\b(?:hr|heart\s*rate|pulse)\s*[:=]?\s*(\d{2,3})\b",
    _RE_FLAGS,
)
_TEMP_F_RE = re.compile(
    r"\b(?:temp(?:erature)?|t)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*(?:°\s*)?f(?:ahrenheit)?\b"
    r"|\b(\d{2,3}(?:\.\d+)?)\s*°\s*f\b",
    _RE_FLAGS,
)
_TEMP_C_RE = re.compile(
    r"\b(?:temp(?:erature)?|t)\s*[:=]?\s*(\d{2}(?:\.\d+)?)\s*(?:°\s*)?c(?:elsius)?\b"
    r"|\b(\d{2}(?:\.\d+)?)\s*°\s*c\b",
    _RE_FLAGS,
)
_TEMP_BARE_RE = re.compile(
    r"\btemp(?:erature)?\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\b",
    _RE_FLAGS,
)
_SPO2_RE = re.compile(
    r"\b(?:spo2|o2\s*sat(?:uration)?|oxygen\s*sat(?:uration)?)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\s*%?",
    _RE_FLAGS,
)
_RR_RE = re.compile(
    r"\b(?:rr|resp(?:iratory)?\s*rate|respirations)\s*[:=]?\s*(\d{1,2})\b",
    _RE_FLAGS,
)
_GLUCOSE_RE = re.compile(
    r"\b(?:bg|bgl|blood\s*glucose|glucose)\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)\b",
    _RE_FLAGS,
)


@dataclass
class StructuredVisit:
    """Output of structure_visit, before any LLM wording."""

    visit: Visit
    vitals: Vitals
    flags: list[ReviewFlag]
    filled_from_notes: list[str] = field(default_factory=list)


def celsius_to_fahrenheit(celsius: float) -> float:
    if isinstance(celsius, bool) or not isinstance(celsius, (int, float)):
        raise TypeError(
            f"celsius must be a number, got {type(celsius).__name__}"
        )
    value = float(celsius)
    if not math.isfinite(value):
        raise ValueError("celsius must be a finite number")
    return round((value * 9.0 / 5.0) + 32.0, 1)


def _last_group(matches: list[re.Match[str]], *group_indexes: int) -> str | None:
    if not matches:
        return None
    match = matches[-1]
    for index in group_indexes:
        value = match.group(index)
        if value is not None:
            return value
    return None


def _as_int(text: str | None) -> int | None:
    if text is None:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _as_float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def parse_vitals_from_notes(notes: str) -> Vitals:
    """Pull known vital tokens out of free text. Last match wins."""
    if notes is None:
        return Vitals()
    if not isinstance(notes, str):
        raise TypeError(f"notes must be a string, got {type(notes).__name__}")
    if not notes:
        return Vitals()

    systolic = None
    diastolic = None
    bp_matches = list(_BP_RE.finditer(notes))
    if bp_matches:
        match = bp_matches[-1]
        systolic = _as_int(match.group(1) or match.group(3))
        diastolic = _as_int(match.group(2) or match.group(4))

    hr = _as_int(_last_group(list(_HR_RE.finditer(notes)), 1))
    rr = _as_int(_last_group(list(_RR_RE.finditer(notes)), 1))
    spo2 = _as_float(_last_group(list(_SPO2_RE.finditer(notes)), 1))
    glucose = _as_float(_last_group(list(_GLUCOSE_RE.finditer(notes)), 1))

    temp_f = _as_float(_last_group(list(_TEMP_F_RE.finditer(notes)), 1, 2))
    if temp_f is None:
        temp_c = _as_float(_last_group(list(_TEMP_C_RE.finditer(notes)), 1, 2))
        if temp_c is not None:
            temp_f = celsius_to_fahrenheit(temp_c)
    if temp_f is None:
        bare = _as_float(_last_group(list(_TEMP_BARE_RE.finditer(notes)), 1))
        if bare is not None:
            if 95.0 <= bare <= 107.0:
                temp_f = bare
            elif 34.0 <= bare <= 42.0:
                temp_f = celsius_to_fahrenheit(bare)

    return Vitals(
        temperature_f=temp_f,
        systolic_mmhg=systolic,
        diastolic_mmhg=diastolic,
        heart_rate_bpm=hr,
        respiratory_rate=rr,
        spo2_percent=spo2,
        blood_glucose_mgdl=glucose,
    )


def merge_vitals(primary: Vitals | None, fallback: Vitals | None) -> Vitals:
    """Structured values win. Parsed values fill empty fields."""
    left = primary or Vitals()
    right = fallback or Vitals()
    data: dict[str, Any] = {}
    for name in VITAL_FIELD_NAMES:
        value = getattr(left, name)
        if value is None:
            value = getattr(right, name)
        data[name] = value
    return Vitals.model_validate(data)


def fields_filled_from_notes(structured: Vitals | None, parsed: Vitals) -> list[str]:
    filled: list[str] = []
    source = structured or Vitals()
    for name in VITAL_FIELD_NAMES:
        if getattr(source, name) is None and getattr(parsed, name) is not None:
            filled.append(name)
    return filled


def is_in_band(value: float, low: float, high: float) -> bool:
    return low <= value <= high


def lookup_value(visit: Visit, vitals: Vitals, path: str) -> Any:
    if not isinstance(path, str) or not path:
        raise ValueError(f"invalid field path {path!r}")
    if path.startswith("vitals."):
        attr = path.split(".", 1)[1]
        if not attr or attr not in VITAL_FIELD_NAMES:
            raise ValueError(f"unknown vitals field {path!r}")
        return getattr(vitals, attr)
    if path not in visit.__class__.model_fields:
        raise ValueError(f"unknown field path {path!r}")
    return getattr(visit, path)


def is_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    if isinstance(value, Mapping) and len(value) == 0:
        return False
    if isinstance(value, (list, tuple)):
        return any(is_present(item) for item in value)
    return True


def missing_required(visit: Visit, vitals: Vitals) -> list[ReviewFlag]:
    flags: list[ReviewFlag] = []
    for path in required_fields_for(visit.service):
        value = lookup_value(visit, vitals, path)
        if is_present(value):
            continue
        flags.append(
            ReviewFlag(
                code=FlagCode.MISSING_REQUIRED.value,
                field=path,
                message=(
                    f"{path} is required for {SERVICE_SPECS[visit.service].label} "
                    "and is missing. Fill it before sign-off."
                ),
                action="clinician_review",
            )
        )
    return flags


def _validated_bands(
    bands: Mapping[str, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]]:
    active = dict(DEFAULT_VITAL_BANDS)
    if bands is None:
        return active
    if not isinstance(bands, Mapping):
        raise TypeError("bands must be a mapping of field name to (low, high)")
    for name, pair in bands.items():
        if name not in DEFAULT_VITAL_BANDS:
            continue
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"band for {name!r} must be a (low, high) pair, got {pair!r}"
            )
        low, high = pair
        if isinstance(low, bool) or isinstance(high, bool):
            raise ValueError(f"band for {name!r} cannot use boolean bounds")
        try:
            low_f = float(low)
            high_f = float(high)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"band for {name!r} must be numeric (low, high)"
            ) from exc
        if not math.isfinite(low_f) or not math.isfinite(high_f):
            raise ValueError(f"band for {name!r} must be finite numbers")
        if low_f > high_f:
            raise ValueError(
                f"band for {name!r} has low {low_f:g} greater than high {high_f:g}"
            )
        active[name] = (low_f, high_f)
    return active


def flag_vital_ranges(
    vitals: Vitals,
    bands: Mapping[str, tuple[float, float]] | None = None,
) -> list[ReviewFlag]:
    if not isinstance(vitals, Vitals):
        raise TypeError("vitals must be a Vitals instance")
    active = _validated_bands(bands)
    flags: list[ReviewFlag] = []
    for name in VITAL_FIELD_NAMES:
        value = getattr(vitals, name)
        if value is None:
            continue
        low, high = active[name]
        if is_in_band(float(value), low, high):
            continue
        unit = VITAL_UNITS[name]
        label = VITAL_LABELS[name]
        flags.append(
            ReviewFlag(
                code=FlagCode.OUT_OF_RANGE.value,
                field=name,
                message=(
                    f"{label} {value:g} {unit} is outside {low:g}-{high:g} {unit}. "
                    "Flag for clinician review. Not a diagnosis."
                ),
                value=f"{value:g} {unit}",
                expected=f"{low:g}-{high:g} {unit}",
                action="clinician_review",
            )
        )
    return flags


def structure_visit(
    visit: Visit,
    bands: Mapping[str, tuple[float, float]] | None = None,
) -> StructuredVisit:
    if not isinstance(visit, Visit):
        raise TypeError("visit must be a Visit instance")
    parsed = parse_vitals_from_notes(visit.notes)
    merged = merge_vitals(visit.vitals, parsed)
    filled = fields_filled_from_notes(visit.vitals, parsed)
    flags = missing_required(visit, merged) + flag_vital_ranges(merged, bands)
    return StructuredVisit(
        visit=visit,
        vitals=merged,
        flags=flags,
        filled_from_notes=filled,
    )
