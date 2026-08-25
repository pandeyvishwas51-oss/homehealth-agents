"""Append-only local audit log (JSONL)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rxtriage.models import TriageReport

DEFAULT_AUDIT_DIR = Path.home() / ".rxtriage"
DEFAULT_AUDIT_FILE = DEFAULT_AUDIT_DIR / "audit.jsonl"


class AuditError(Exception):
    """Audit log is missing, unreadable, or not valid JSONL."""


def hash_bytes(data: bytes) -> str:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"hash_bytes expects bytes, not {type(data).__name__}")
    return hashlib.sha256(bytes(data)).hexdigest()


def hash_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError(f"hash_text expects str, not {type(text).__name__}")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("text contains unpaired surrogate code points") from exc
    return hash_bytes(encoded)


def audit_path(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    env = os.environ.get("RXTRIAGE_AUDIT_LOG")
    if env:
        return Path(env)
    return DEFAULT_AUDIT_FILE


def append_audit(
    report: TriageReport,
    *,
    path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write one JSON line. Never rewrite prior records."""

    if not isinstance(report, TriageReport):
        raise TypeError(f"append_audit expects a TriageReport, not {type(report).__name__}")
    target = audit_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": report.timestamp.astimezone(timezone.utc).isoformat(),
        "input_hash": report.input_hash,
        "model_used": report.model_used,
        "source_kind": report.source_kind,
        "degraded": report.degraded,
        "refusal": report.refusal,
        "extracted_items": [d.item.model_dump(mode="json") for d in report.decisions],
        "decisions": [
            {
                "action": d.action.value,
                "reason": d.reason,
                "confidence": d.confidence,
                "medication_name": d.item.medication_name,
                "service_id": d.match.service_id,
            }
            for d in report.decisions
        ],
        "reason": _overall_reason(report),
        "notices": report.notices,
    }
    if extra:
        if not isinstance(extra, dict):
            raise TypeError("extra must be a dict or None")
        record["extra"] = extra
    line = json.dumps(record, ensure_ascii=True, sort_keys=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return target


def read_audit(path: str | Path | None = None) -> list[dict[str, Any]]:
    target = audit_path(path)
    if not target.is_file():
        return []
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise AuditError(f"Audit log is not valid UTF-8: {target}") from exc
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AuditError(f"Audit log line {lineno} is not valid JSON: {target}") from exc
        if not isinstance(parsed, dict):
            raise AuditError(f"Audit log line {lineno} must be a JSON object: {target}")
        records.append(parsed)
    return records


def _overall_reason(report: TriageReport) -> str:
    if not report.decisions:
        return "No extractable items; needs doctor review."
    parts = [f"{d.item.medication_name}: {d.action.value} ({d.reason})" for d in report.decisions]
    return " | ".join(parts)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
