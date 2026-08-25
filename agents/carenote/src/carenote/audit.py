"""Append-only JSONL audit log for every visit draft."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from carenote.models import Visit, VisitRecord

DEFAULT_AUDIT_NAME = ".carenote_audit.jsonl"


def default_audit_path() -> Path:
    override = os.environ.get("CARENOTE_AUDIT_LOG")
    if override:
        return Path(override)
    return Path.cwd() / DEFAULT_AUDIT_NAME


def record_draft(
    *,
    visit: Visit,
    record: VisitRecord,
    reason: str,
    path: Path | None = None,
) -> Path:
    target = path or default_audit_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "visit_id": visit.id,
        "inputs": visit.model_dump(mode="json"),
        "draft": record.model_dump(mode="json"),
        "reason": reason,
        "model": record.model,
        "draft_source": record.draft_source,
        "status": record.status,
        "flags": [flag.model_dump() for flag in record.review_flags],
        "clinician_signoff_required": record.clinician_signoff_required,
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")
    return target
