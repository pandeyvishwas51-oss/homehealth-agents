from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from rxtriage.audit import append_audit, audit_path, hash_text, read_audit
from rxtriage.models import (
    Action,
    ImpliedService,
    RiskClass,
    Route,
    RxItem,
    ServiceMatch,
    TriageDecision,
    TriageReport,
)


def _report() -> TriageReport:
    item = RxItem(
        medication_name="ceftriaxone",
        strength="1 g",
        route=Route.IM,
        implied_service=ImpliedService.INJECTION,
        confidence=0.9,
    )
    match = ServiceMatch(
        service_id="im_injection",
        service_name="IM injection",
        catalog_matched=True,
        home_deliverable=True,
        risk_class=RiskClass.LOW,
        medication_known=True,
    )
    decision = TriageDecision(
        action=Action.DELIVER_NOW,
        reason="ok",
        confidence=0.9,
        item=item,
        match=match,
    )
    return TriageReport(
        input_hash=hash_text("sample"),
        model_used="offline-demo",
        timestamp=datetime(2026, 2, 1, tzinfo=timezone.utc),
        source_kind="text",
        decisions=[decision],
        summary="summary",
        notices=["notice"],
    )


def test_append_only_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    first = append_audit(_report(), path=path)
    second = append_audit(_report(), path=path, extra={"run": 2})
    assert first == second
    records = read_audit(path)
    assert len(records) == 2
    assert records[0]["input_hash"] == hash_text("sample")
    assert records[0]["model_used"] == "offline-demo"
    assert records[0]["extracted_items"][0]["medication_name"] == "ceftriaxone"
    assert records[0]["decisions"][0]["action"] == "deliver_now"
    assert records[1]["extra"]["run"] == 2
    # Original first line is still intact (append-only).
    raw = path.read_text(encoding="utf-8").splitlines()
    assert len(raw) == 2


def test_read_missing_log_is_empty(tmp_path: Path) -> None:
    assert read_audit(tmp_path / "missing.jsonl") == []


def test_audit_path_env_and_override(monkeypatch, tmp_path: Path) -> None:
    env_path = tmp_path / "from-env.jsonl"
    monkeypatch.setenv("RXTRIAGE_AUDIT_LOG", str(env_path))
    assert audit_path() == env_path
    override = tmp_path / "override.jsonl"
    assert audit_path(override) == override


def test_empty_report_reason(tmp_path: Path) -> None:
    report = TriageReport(
        input_hash="abc",
        model_used="offline-demo",
        timestamp=datetime.now(timezone.utc),
        source_kind="text",
        decisions=[],
        summary="none",
    )
    target = tmp_path / "empty.jsonl"
    append_audit(report, path=target)
    records = read_audit(target)
    assert "No extractable items" in records[0]["reason"]
