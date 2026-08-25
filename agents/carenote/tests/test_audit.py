"""Append-only JSONL audit log."""

from __future__ import annotations

import json

from carenote.agent import run
from carenote.audit import default_audit_path, record_draft
from carenote.models import FollowUp, VisitRecord

from tests.conftest import make_visit, make_vitals


def test_default_audit_path_env_and_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CARENOTE_AUDIT_LOG", raising=False)
    assert default_audit_path() == tmp_path / ".carenote_audit.jsonl"
    monkeypatch.setenv("CARENOTE_AUDIT_LOG", str(tmp_path / "custom.jsonl"))
    assert default_audit_path() == tmp_path / "custom.jsonl"


def test_run_appends_two_records(tmp_path):
    path = tmp_path / "nested" / "audit.jsonl"
    visit = make_visit()
    run(visit, use_llm=False, audit_path=path)
    run(visit, use_llm=False, audit_path=path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["visit_id"] == visit.id
    assert first["inputs"]["patient_ref"] == "Patient-Z00"
    assert first["draft"]["status"] == "unsigned"
    assert first["reason"]
    assert first["model"] is None
    assert first["clinician_signoff_required"] is True
    assert "timestamp" in first
    assert first["draft_source"] == "template"


def test_record_draft_direct(tmp_path):
    path = tmp_path / "one.jsonl"
    visit = make_visit(id="vis-x")
    record = VisitRecord(
        visit_id="vis-x",
        patient_ref="Patient-Z00",
        service="injection",
        provider_role="RN",
        what_was_done="draft",
        observations="notes",
        vitals=make_vitals(),
        follow_up=FollowUp(),
        check_in_draft="hello",
        draft_source="template",
    )
    written = record_draft(
        visit=visit,
        record=record,
        reason="template: no model used; unsigned pending clinician review; nothing sent",
        path=path,
    )
    assert written == path
    payload = json.loads(path.read_text())
    assert payload["visit_id"] == "vis-x"
    assert payload["status"] == "unsigned"
    assert payload["flags"] == []
