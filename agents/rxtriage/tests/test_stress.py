from __future__ import annotations

import time
from pathlib import Path

from rxtriage.audit import append_audit, hash_text, read_audit
from rxtriage.catalog import ServiceCatalog
from rxtriage.extract import extract_prescription, extract_text_offline
from datetime import datetime, timezone

from rxtriage.models import Action, ImpliedService, Route, TriageReport
from rxtriage.pipeline import run_triage
from rxtriage.triage import decide, decide_all
from tests.helpers import make_item, make_match

KNOWN = ["ceftriaxone", "amoxicillin", "vancomycin", "oxycodone", "cisplatin"]


def test_offline_parser_thousands_of_lines_stays_correct() -> None:
    lines = [f"{i}. Ceftriaxone 1 g IM once daily" for i in range(4000)]
    text = "\n".join(lines)
    start = time.perf_counter()
    items = extract_text_offline(text, known_names=KNOWN)
    elapsed = time.perf_counter() - start
    assert elapsed < 8
    assert len(items) == 4000
    assert all(i.medication_name.lower() == "ceftriaxone" for i in items)
    assert all(i.route == Route.IM for i in items)
    assert all(0.0 <= i.confidence <= 1.0 for i in items)


def test_offline_parser_very_long_string_does_not_hang() -> None:
    blob = ("x" * 50_000) + "\nCeftriaxone 1 g IM once daily\n" + ("y" * 50_000)
    start = time.perf_counter()
    items = extract_text_offline(blob, known_names=KNOWN)
    elapsed = time.perf_counter() - start
    assert elapsed < 3
    assert any(i.medication_name.lower() == "ceftriaxone" for i in items)


def test_pipeline_thousands_of_items(tmp_path: Path, catalog: ServiceCatalog) -> None:
    text = "\n".join(["Ceftriaxone 1 g IM once daily"] * 2500)
    start = time.perf_counter()
    report = run_triage(
        text,
        catalog=catalog,
        force_offline=True,
        write_audit=False,
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 10
    assert len(report.decisions) == 2500
    assert all(d.action == Action.DELIVER_NOW for d in report.decisions)


def test_catalog_lookup_many_queries(catalog: ServiceCatalog) -> None:
    names = ["ceftriaxone", "Rocephin", "unknown-drug", "ns", "cons", "insulin glargine"] * 500
    start = time.perf_counter()
    hits = [catalog.lookup_medication(n) for n in names]
    elapsed = time.perf_counter() - start
    assert elapsed < 3
    assert hits[0] is not None and hits[0].name == "ceftriaxone"
    assert hits[3] is not None and hits[3].name == "normal saline"
    assert hits[4] is None


def test_decide_all_thousands() -> None:
    items = [make_item() for _ in range(3000)]
    matches = [make_match() for _ in range(3000)]
    start = time.perf_counter()
    decisions = decide_all(items, matches)
    elapsed = time.perf_counter() - start
    assert elapsed < 3
    assert len(decisions) == 3000
    assert all(d.action == Action.DELIVER_NOW for d in decisions)


def test_audit_many_records_and_long_name(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    item = make_item("Z" * 10_000)
    decision = decide(item, make_match())
    report = TriageReport(
        input_hash=hash_text("long"),
        model_used="offline-demo",
        timestamp=datetime.now(timezone.utc),
        source_kind="text",
        decisions=[decision],
        summary="s",
    )
    start = time.perf_counter()
    for _ in range(200):
        append_audit(report, path=path)
    elapsed = time.perf_counter() - start
    assert elapsed < 3
    records = read_audit(path)
    assert len(records) == 200
    assert len(records[0]["decisions"][0]["medication_name"]) == 10_000


def test_extract_prescription_many_unknown_lines() -> None:
    text = "\n".join([f"?? illegible line {i}" for i in range(1000)])
    result = extract_prescription(text, known_names=KNOWN)
    assert len(result.items) == 1000
    assert all(i.confidence < 0.7 for i in result.items)


def test_lab_and_injection_mixed_volume() -> None:
    chunks = []
    for i in range(500):
        chunks.append(f"Ceftriaxone 1 g IM once daily #{i}")
        chunks.append(f"CBC lab draw #{i}")
    items = extract_text_offline("\n".join(chunks), known_names=KNOWN)
    injections = [i for i in items if i.implied_service == ImpliedService.INJECTION]
    labs = [i for i in items if i.implied_service == ImpliedService.LAB_DRAW]
    assert len(injections) == 500
    assert len(labs) == 500
