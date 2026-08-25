"""Append-only JSONL audit log."""

from __future__ import annotations

import json
from pathlib import Path

from dispatch.agent import run
from dispatch.audit import default_audit_path, record_recommendation
from dispatch.models import DispatchPlan

from tests.conftest import make_provider, make_request


def test_default_audit_path_env_and_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DISPATCH_AUDIT_LOG", raising=False)
    assert default_audit_path() == tmp_path / ".dispatch_audit.jsonl"
    monkeypatch.setenv("DISPATCH_AUDIT_LOG", str(tmp_path / "custom.jsonl"))
    assert default_audit_path() == tmp_path / "custom.jsonl"


def test_run_appends_two_records(tmp_path):
    path = tmp_path / "nested" / "audit.jsonl"
    request = make_request()
    providers = [make_provider()]
    run(request, providers, use_llm=False, audit_path=path)
    run(request, providers, use_llm=False, audit_path=path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["request_id"] == request.id
    assert first["chosen"][0]["provider_id"] == "prov-test"
    assert first["reason"]
    assert first["model"] is None
    assert first["needs_ops_confirmation"] is True
    assert "timestamp" in first
    assert first["inputs"]["request"]["id"] == request.id


def test_record_recommendation_direct(tmp_path):
    path = tmp_path / "one.jsonl"
    plan = DispatchPlan(
        request_id="vis-x",
        recommended=[],
        explanation="none",
        explanation_source="rules",
    )
    written = record_recommendation(
        request=make_request(id="vis-x"),
        providers=[],
        plan=plan,
        path=path,
    )
    assert written == path
    payload = json.loads(path.read_text())
    assert payload["chosen"] == []
