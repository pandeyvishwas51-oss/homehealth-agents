"""Deterministic segmentation, scoring, and consent filtering.

No network. No model. Fully unit tested.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from grow.models import (
    GrowthPlan,
    Patient,
    ReactivationTarget,
    ReferralCandidate,
    Segment,
)

DEFAULT_SERVICE_VALUES: dict[str, float] = {
    "post_surgical": 0.90,
    "infusion": 0.88,
    "elder_care": 0.85,
    "wound_care": 0.80,
    "palliative": 0.80,
    "nursing": 0.75,
    "physiotherapy": 0.70,
    "maternal_care": 0.70,
    "diagnostics": 0.45,
    "general": 0.40,
}

UNKNOWN_SERVICE_VALUE = 0.40
EMPTY_SERVICE_VALUE = 0.30

RECENCY_WEIGHT = 0.40
FREQUENCY_WEIGHT = 0.35
VALUE_WEIGHT = 0.25

# Visit counts at or below this, with a recent last visit, count as new.
DEFAULT_NEW_MAX_VISITS = 2
DEFAULT_MIN_REGULAR_VISITS = 3
DEFAULT_ACTIVE_DAYS = 30
DEFAULT_LAPSE_DAYS = 90
DEFAULT_SATISFACTION_MIN = 4.0
FREQUENCY_CAP_VISITS = 12.0
RECENCY_HALFLIFE_DAYS = 30.0


@dataclass(frozen=True)
class SegmentConfig:
    as_of: date
    active_days: int = DEFAULT_ACTIVE_DAYS
    lapse_days: int = DEFAULT_LAPSE_DAYS
    min_regular_visits: int = DEFAULT_MIN_REGULAR_VISITS
    new_max_visits: int = DEFAULT_NEW_MAX_VISITS
    satisfaction_min: float = DEFAULT_SATISFACTION_MIN
    recency_weight: float = RECENCY_WEIGHT
    frequency_weight: float = FREQUENCY_WEIGHT
    value_weight: float = VALUE_WEIGHT
    service_values: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SERVICE_VALUES)
    )

    def __post_init__(self) -> None:
        for name, value in (
            ("active_days", self.active_days),
            ("lapse_days", self.lapse_days),
            ("min_regular_visits", self.min_regular_visits),
            ("new_max_visits", self.new_max_visits),
        ):
            if isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0")
        for name, value in (
            ("recency_weight", self.recency_weight),
            ("frequency_weight", self.frequency_weight),
            ("value_weight", self.value_weight),
            ("satisfaction_min", self.satisfaction_min),
        ):
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0")
        for key, amount in self.service_values.items():
            if isinstance(amount, bool) or not math.isfinite(amount):
                raise ValueError(f"service value for {key!r} must be a finite number")

    def window_snapshot(self) -> dict[str, int | float]:
        return {
            "active_days": self.active_days,
            "lapse_days": self.lapse_days,
            "min_regular_visits": self.min_regular_visits,
            "new_max_visits": self.new_max_visits,
            "satisfaction_min": self.satisfaction_min,
        }


def require_unique_patient_ids(patients: list[Patient]) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for patient in patients:
        if patient.id in seen:
            dupes.add(patient.id)
        seen.add(patient.id)
    if dupes:
        raise ValueError("Duplicate patient id(s): " + ", ".join(sorted(dupes)))


def days_since(patient: Patient, as_of: date) -> int:
    return (as_of - patient.last_visit).days


def classify(patient: Patient, config: SegmentConfig) -> Segment:
    """Assign one of active, lapsing, churned, new.

    - new: few visits and last visit within the active window
    - active: last visit within the active window (and not new)
    - lapsing: was regular, last visit after the active window but within the
      lapse window
    - churned: everyone else (stale regulars, and infrequent patients whose
      last visit is outside the active window)
    """
    elapsed = days_since(patient, config.as_of)
    if patient.visit_count <= config.new_max_visits and elapsed <= config.active_days:
        return Segment.NEW
    if elapsed <= config.active_days:
        return Segment.ACTIVE
    if (
        patient.visit_count >= config.min_regular_visits
        and elapsed <= config.lapse_days
    ):
        return Segment.LAPSING
    return Segment.CHURNED


def consented(patient: Patient) -> bool:
    return patient.opted_in is True


def service_value(service_types: list[str], table: dict[str, float] | None = None) -> float:
    values = table if table is not None else DEFAULT_SERVICE_VALUES
    if not service_types:
        return EMPTY_SERVICE_VALUE
    return max(values.get(item, UNKNOWN_SERVICE_VALUE) for item in service_types)


def recency_component(days: int) -> float:
    """Higher when the last visit is more recent. Always in (0, 1]."""
    gap = max(int(days), 0)
    try:
        value = 1.0 / (1.0 + gap / RECENCY_HALFLIFE_DAYS)
    except OverflowError:
        return math.ldexp(1.0, -1022)
    if not math.isfinite(value) or value <= 0.0:
        return math.ldexp(1.0, -1022)
    return value


def frequency_component(visit_count: int) -> float:
    visits = max(int(visit_count), 0)
    try:
        return min(visits / FREQUENCY_CAP_VISITS, 1.0)
    except OverflowError:
        return 1.0


def score_parts(
    patient: Patient, config: SegmentConfig
) -> tuple[float, float, float, float]:
    elapsed = days_since(patient, config.as_of)
    recency = recency_component(elapsed)
    frequency = frequency_component(patient.visit_count)
    value = service_value(patient.service_types, config.service_values)
    total = (
        config.recency_weight * recency
        + config.frequency_weight * frequency
        + config.value_weight * value
    )
    return recency, frequency, value, round(total, 4)


def _reactivation_reasons(
    patient: Patient,
    segment: Segment,
    elapsed: int,
    recency: float,
    frequency: float,
    value: float,
    config: SegmentConfig,
) -> list[str]:
    reasons: list[str] = []
    if segment is Segment.LAPSING:
        reasons.append(
            f"regular patient with no visit for {elapsed} days (inside the {config.lapse_days}-day lapse window)"
        )
    else:
        reasons.append(
            f"no visit for {elapsed} days (past the {config.lapse_days}-day lapse window)"
        )
    if patient.visit_count >= 8:
        reasons.append(f"high visit history ({patient.visit_count} visits)")
    elif patient.visit_count >= config.min_regular_visits:
        reasons.append(f"was regular ({patient.visit_count} visits)")
    else:
        reasons.append(f"few prior visits ({patient.visit_count})")
    if value >= 0.8:
        reasons.append(
            "used higher-value services: " + ", ".join(patient.service_types)
        )
    elif patient.service_types:
        reasons.append("services used: " + ", ".join(patient.service_types))
    else:
        reasons.append("no service types on file")
    reasons.append(
        f"score parts recency={recency:.2f} frequency={frequency:.2f} value={value:.2f}"
    )
    return reasons


def score_reactivation(patient: Patient, config: SegmentConfig) -> ReactivationTarget:
    segment = classify(patient, config)
    elapsed = days_since(patient, config.as_of)
    recency, frequency, value, total = score_parts(patient, config)
    return ReactivationTarget(
        patient_id=patient.id,
        segment=segment,
        score=total,
        days_since_visit=elapsed,
        visit_count=patient.visit_count,
        service_types=list(patient.service_types),
        area=patient.area,
        reasons=_reactivation_reasons(
            patient, segment, elapsed, recency, frequency, value, config
        ),
    )


def is_reactivation_segment(segment: Segment) -> bool:
    return segment in (Segment.LAPSING, Segment.CHURNED)


def referral_eligible(patient: Patient, segment: Segment, config: SegmentConfig) -> bool:
    if not consented(patient):
        return False
    if segment is not Segment.ACTIVE:
        return False
    if patient.satisfaction is None:
        return False
    if patient.satisfaction < config.satisfaction_min:
        return False
    return True


def _referral_reasons(patient: Patient, elapsed: int, config: SegmentConfig) -> list[str]:
    reasons = [
        f"active (last visit {elapsed} days ago, within {config.active_days} days)",
        f"satisfaction {patient.satisfaction:.1f} (threshold {config.satisfaction_min:.1f})",
        "opted in to outreach",
    ]
    if patient.visit_count >= 6:
        reasons.append(f"established history ({patient.visit_count} visits)")
    return reasons


def group_segments(
    patients: list[Patient], config: SegmentConfig
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {item.value: [] for item in Segment}
    for patient in patients:
        grouped[classify(patient, config).value].append(patient.id)
    return grouped


def rank_reactivation(
    patients: list[Patient], config: SegmentConfig
) -> list[ReactivationTarget]:
    """Rank opted-in lapsing and churned patients. Highest score first."""
    ranked: list[ReactivationTarget] = []
    for patient in patients:
        if not consented(patient):
            continue
        segment = classify(patient, config)
        if not is_reactivation_segment(segment):
            continue
        ranked.append(score_reactivation(patient, config))
    ranked.sort(key=lambda row: (-row.score, -row.visit_count, row.patient_id))
    return ranked


def select_referrals(
    patients: list[Patient], config: SegmentConfig
) -> list[ReferralCandidate]:
    """Active, recent, satisfied, opted-in patients."""
    chosen: list[ReferralCandidate] = []
    for patient in patients:
        segment = classify(patient, config)
        if not referral_eligible(patient, segment, config):
            continue
        elapsed = days_since(patient, config.as_of)
        chosen.append(
            ReferralCandidate(
                patient_id=patient.id,
                days_since_visit=elapsed,
                visit_count=patient.visit_count,
                satisfaction=patient.satisfaction if patient.satisfaction is not None else 0.0,
                service_types=list(patient.service_types),
                area=patient.area,
                reasons=_referral_reasons(patient, elapsed, config),
            )
        )
    chosen.sort(
        key=lambda row: (-row.satisfaction, row.days_since_visit, -row.visit_count, row.patient_id)
    )
    return chosen


def excluded_from_outreach(patients: list[Patient]) -> list[str]:
    return [patient.id for patient in patients if not consented(patient)]


def build_plan(patients: list[Patient], config: SegmentConfig) -> GrowthPlan:
    """Build a plan without drafts. Drafting is a separate, optional step."""
    require_unique_patient_ids(patients)
    segments = group_segments(patients, config)
    reactivation = rank_reactivation(patients, config)
    referrals = select_referrals(patients, config)
    counts = {name: len(ids) for name, ids in segments.items()}
    counts["total"] = len(patients)
    counts["opted_in"] = sum(1 for patient in patients if consented(patient))
    counts["excluded_from_outreach"] = len(patients) - counts["opted_in"]
    counts["reactivation"] = len(reactivation)
    counts["referrals"] = len(referrals)
    return GrowthPlan(
        as_of=config.as_of,
        generated_at=datetime.now(timezone.utc),
        windows=config.window_snapshot(),
        counts=counts,
        segments=segments,
        reactivation=reactivation,
        referrals=referrals,
        drafts=[],
        excluded_from_outreach=excluded_from_outreach(patients),
    )
