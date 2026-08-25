from __future__ import annotations

import json
from pathlib import Path

import pytest

from rxtriage import __version__
from rxtriage.cli import main
from rxtriage.models import Action
from rxtriage.pipeline import run_triage
from tests.helpers import SAMPLES


@pytest.fixture
def audit_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    log = tmp_path / "audit.jsonl"
    monkeypatch.setenv("RXTRIAGE_AUDIT_LOG", str(log))
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_API_KEY", "LITELLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return log


def test_pipeline_easy_injection(audit_env: Path) -> None:
    report = run_triage(str(SAMPLES / "01_easy_injection.txt"), force_offline=True)
    assert report.degraded is True
    assert report.model_used == "offline-demo"
    assert report.deliver_now
    assert all(d.action == Action.DELIVER_NOW for d in report.decisions)
    assert "Ceftriaxone" in report.summary or "ceftriaxone" in report.summary.lower()
    assert audit_env.is_file()


def test_pipeline_iv_needs_review(audit_env: Path) -> None:
    report = run_triage(str(SAMPLES / "02_iv_infusion.txt"), force_offline=True)
    assert report.needs_doctor_review
    assert not report.deliver_now


def test_pipeline_unreadable_and_controlled(audit_env: Path) -> None:
    unread = run_triage(str(SAMPLES / "03_unreadable.txt"), force_offline=True)
    controlled = run_triage(str(SAMPLES / "04_controlled_drug.txt"), force_offline=True)
    assert unread.needs_doctor_review
    assert all(d.action != Action.DELIVER_NOW for d in unread.decisions)
    assert controlled.needs_doctor_review
    assert "controlled" in controlled.decisions[0].reason.lower()


def test_pipeline_oral_and_lab_can_deliver(audit_env: Path) -> None:
    report = run_triage(str(SAMPLES / "05_oral_and_lab.txt"), force_offline=True)
    actions = {d.action for d in report.decisions}
    assert Action.DELIVER_NOW in actions
    assert Action.NEEDS_DOCTOR_REVIEW not in actions or len(report.deliver_now) >= 1


def test_pipeline_unknown_and_chemo(audit_env: Path) -> None:
    report = run_triage(str(SAMPLES / "06_unknown_and_chemo.txt"), force_offline=True)
    actions = {d.item.medication_name.lower(): d.action for d in report.decisions}
    assert any("zorvaxetil" in name and action == Action.NEEDS_DOCTOR_REVIEW for name, action in actions.items())
    assert any("cisplatin" in name and action == Action.NOT_DELIVERABLE for name, action in actions.items())


def test_pipeline_literal_text(audit_env: Path) -> None:
    report = run_triage("Ceftriaxone 1 g IM once daily")
    assert report.source_kind == "text"
    assert report.decisions


def test_cli_run_and_demo(audit_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", str(SAMPLES / "01_easy_injection.txt")])
    captured = capsys.readouterr()
    assert code == 0
    assert "Deliver now" in captured.out
    code = main(["demo"])
    captured = capsys.readouterr()
    assert code == 0
    assert "01_easy_injection.txt" in captured.out
    assert "Needs doctor review" in captured.out


def test_cli_json(audit_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", str(SAMPLES / "04_controlled_drug.txt"), "--json"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["decisions"][0]["action"] == "needs_doctor_review"


def test_cli_missing_catalog(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", "Ceftriaxone 1 g IM once daily", "--catalog", str(tmp_path / "nope.json")])
    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err


def test_version_exposed() -> None:
    assert __version__ == "0.1.0"
