"""Append-only JSONL audit log for every outreach draft."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from grow.models import DraftedMessage, Patient, Segment

DEFAULT_AUDIT_PATH = Path("logs/grow-audit.jsonl")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def audit_record(
    patient: Patient,
    segment: Segment,
    draft: DraftedMessage,
    *,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    stamped = timestamp or utc_now()
    return {
        "timestamp": stamped.isoformat(),
        "patient_id": patient.id,
        "inputs": {
            "id": patient.id,
            "last_visit": patient.last_visit.isoformat(),
            "visit_count": patient.visit_count,
            "service_types": list(patient.service_types),
            "area": patient.area,
            "satisfaction": patient.satisfaction,
            "opted_in": patient.opted_in,
        },
        "segment": segment.value,
        "kind": draft.kind.value,
        "draft": draft.body,
        "reason": draft.reason,
        "source": draft.source,
        "stop_reason": draft.stop_reason,
        "model": draft.model,
    }


def append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def log_draft(
    path: Path,
    patient: Patient,
    segment: Segment,
    draft: DraftedMessage,
    *,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    record = audit_record(patient, segment, draft, timestamp=timestamp)
    append_record(path, record)
    return record
