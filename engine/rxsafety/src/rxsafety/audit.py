"""Append-only audit of every fetch, extract, and heal. The compliance surface."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rxsafety.models import isoformat, to_jsonable, utcnow
from rxsafety.paths import data_dir


class AuditError(Exception):
    """Audit log is missing, unreadable, or not valid JSONL."""


def audit_path(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    env = os.environ.get("RXSAFETY_AUDIT_LOG", "").strip()
    if env:
        return Path(env)
    return data_dir() / "audit.jsonl"


def append_event(
    kind: str,
    *,
    path: str | Path | None = None,
    **fields: Any,
) -> Path:
    target = audit_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": isoformat(utcnow()),
        "kind": kind,
        **{k: to_jsonable(v) for k, v in fields.items()},
    }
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


def recent_events(kind: str | None = None, *, limit: int = 50, path: str | Path | None = None) -> list[dict[str, Any]]:
    records = read_audit(path)
    if kind:
        records = [r for r in records if r.get("kind") == kind]
    return records[-limit:]
