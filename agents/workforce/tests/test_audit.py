"""Append-only JSONL audit log."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from workforce.agent import run
from workforce.audit import default_audit_path, record_recommendation
from workforce.models import WorkforcePlan

from tests.conftest import make_intake


def test_default_audit_path_env_and_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WORKFORCE_AUDIT_LOG", raising=False)
    assert default_audit_path() == tmp_path / ".workforce_audit.jsonl"
    monkeypatch.setenv("WORKFORCE_AUDIT_LOG", str(tmp_path / "custom.jsonl"))
    assert default_audit_path() == tmp_path / "custom.jsonl"


def test_run_appends_two_records(tmp_path):
    path = tmp_path / "nested" / "audit.jsonl"
    intake = make_intake()
    run(intake, use_llm=False, audit_path=path)
    run(intake, use_llm=False, audit_path=path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["as_of"] == intake.as_of.isoformat()
    assert first["reason"]
    assert first["model"] is None
    assert first["needs_ops_confirmation"] is True
    assert "timestamp" in first
    assert first["inputs"]["provider_count"] == 1
    assert first["inputs"]["forecast_blocks"] == 1
    assert "coverage" in first["recommendation"]


def test_record_recommendation_direct(tmp_path):
    path = tmp_path / "one.jsonl"
    plan = WorkforcePlan(
        generated_at=datetime.now(timezone.utc),
        as_of=make_intake().as_of,
        summary="none",
        explanation_source="rules",
    )
    written = record_recommendation(
        intake=make_intake(),
        plan=plan,
        path=path,
    )
    assert written == path
    payload = json.loads(path.read_text())
    assert payload["recommendation"]["coverage"] == []
    assert payload["recommendation"]["draft_messages"] == []


def test_record_uses_default_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("WORKFORCE_AUDIT_LOG", raising=False)
    plan = WorkforcePlan(
        generated_at=datetime.now(timezone.utc),
        as_of=make_intake().as_of,
        summary="none",
        explanation_source="rules",
    )
    written = record_recommendation(intake=make_intake(), plan=plan)
    assert written == tmp_path / ".workforce_audit.jsonl"
    assert written.is_file()
