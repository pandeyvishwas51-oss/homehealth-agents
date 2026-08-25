from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rxsafety.api import create_app, reset_engine
from rxsafety.audit import append_event, read_audit
from rxsafety.cli import main
from rxsafety.engine import SafetyEngine
from rxsafety.models import DISCLAIMER, HomeCareLevel
from rxsafety.store import KnowledgeStore


def test_store_versions_cards_and_extractors(tmp_path: Path) -> None:
    store = KnowledgeStore(tmp_path / "k")
    versions = store.extractor_versions()
    assert versions["drug_interactions"] == 1
    engine = SafetyEngine(live=False, data_dir=tmp_path / "k", audit_log=tmp_path / "a.jsonl")
    card = engine.card("warfarin")
    saved = store.get_card(card.name)
    assert saved is not None
    assert saved["knowledge_version"] == card.knowledge_version
    assert (tmp_path / "k" / "cards").is_dir()


def test_audit_is_append_only(tmp_path: Path) -> None:
    log = tmp_path / "audit.jsonl"
    append_event("fetch", path=log, identifier="warfarin", source="rxnorm")
    append_event("extract", path=log, identifier="warfarin")
    records = read_audit(log)
    assert [r["kind"] for r in records] == ["fetch", "extract"]
    assert all("timestamp" in r for r in records)


def test_engine_card_and_triage(engine: SafetyEngine) -> None:
    card = engine.card("warfarin")
    assert card.rxcui == "11289"
    assert DISCLAIMER in card.notices
    report = engine.triage(drug="warfarin", patient_meds=["ibuprofen"])
    assert report.findings
    assert report.overall_action in {"nurse_supervised", "escalate_clinician", "not_home"}
    assert any("ibuprofen" in item.with_drug.lower() or "nsaid" in item.with_drug.lower() for item in report.findings[0].interactions) or report.findings[0].home_care_level != HomeCareLevel.HOME_OK


def test_api_routes(tmp_path: Path) -> None:
    reset_engine()
    engine = SafetyEngine(live=False, data_dir=tmp_path / "s", audit_log=tmp_path / "a.jsonl")
    client = TestClient(create_app(data_path=tmp_path / "s", engine=engine))
    card = client.get("/api/rxsafety/drug/amoxicillin")
    assert card.status_code == 200
    body = card.json()
    assert body["rxcui"]
    assert body["boxed_warning"]["cite"]["url"]
    triage = client.post(
        "/api/rxsafety/triage",
        json={"drug": "warfarin", "patient_meds": ["ibuprofen"]},
    )
    assert triage.status_code == 200
    health = client.get("/api/rxsafety/health")
    assert health.status_code == 200
    assert health.json()["extractor_versions"]
    heal = client.post("/api/rxsafety/demo/heal")
    assert heal.status_code == 200
    payload = heal.json()
    assert payload["healed"] is True
    stream = client.post("/api/rxsafety/demo/heal?stream=true")
    assert stream.status_code == 200
    assert "event:" in stream.text
    home = client.get("/")
    assert home.status_code == 200
    assert "rxsafety" in home.text


def test_cli_demo_and_heal_demo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--data-dir", str(tmp_path / "d"), "demo"]) == 0
    out = capsys.readouterr().out
    assert "warfarin" in out.lower() or "Warfarin" in out
    assert "not a medical device" in out.lower()
    assert main(["--data-dir", str(tmp_path / "d"), "heal-demo"]) == 0
    heal_out = capsys.readouterr().out
    assert "Healed" in heal_out or "healed" in heal_out.lower()
    assert main(["--data-dir", str(tmp_path / "d"), "--json", "health"]) == 0
    health = json.loads(capsys.readouterr().out)
    assert "extractor_versions" in health
    sample = Path(__file__).resolve().parents[1] / "samples" / "triage_warfarin.json"
    assert main(["--data-dir", str(tmp_path / "d"), "triage", str(sample)]) == 0
    assert main(["--data-dir", str(tmp_path / "d"), "card", "insulin"]) == 0
