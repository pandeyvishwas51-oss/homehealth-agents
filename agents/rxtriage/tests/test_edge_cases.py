from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from rxtriage.audit import (
    AuditError,
    append_audit,
    hash_bytes,
    hash_text,
    read_audit,
)
from rxtriage.catalog import CatalogError, ServiceCatalog, _norm
from rxtriage.cli import main
from rxtriage.extract import (
    ExtractError,
    extract_prescription,
    extract_text_offline,
    is_image_path,
    load_source,
    _items_from_model_json,
    _parse_json_payload,
)
from rxtriage.models import (
    Action,
    Route,
    RxItem,
    TriageDecision,
)
from rxtriage.pipeline import build_summary, run_triage
from rxtriage.triage import decide, decide_all
from tests.helpers import make_item, make_match

MIN_SERVICE = {
    "id": "oral_med_dropoff",
    "name": "Oral drop-off",
    "implied_service": "none",
    "routes": ["oral"],
    "home_deliverable": True,
    "requires_nurse": False,
    "requires_doctor_signoff": False,
    "risk_class": "low",
    "medication_names": [],
    "constraints": [],
}


def _write_catalog(path: Path, **overrides) -> Path:
    payload = {
        "version": "1",
        "low_confidence_threshold": 0.7,
        "services": [MIN_SERVICE],
        "known_medications": [{"name": "amoxicillin", "aliases": [], "risk_class": "low"}],
    }
    payload.update(overrides)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# --- models / wrong types / missing fields ---


def test_rxitem_rejects_missing_and_wrong_types() -> None:
    with pytest.raises(ValidationError):
        RxItem.model_validate({})
    with pytest.raises(ValidationError):
        RxItem.model_validate({"medication_name": "x"})
    with pytest.raises(ValidationError):
        RxItem.model_validate({"medication_name": None, "confidence": 0.5})
    with pytest.raises(ValidationError):
        RxItem.model_validate({"medication_name": 123, "confidence": 0.5})
    with pytest.raises(ValidationError):
        RxItem.model_validate({"medication_name": "x", "confidence": None})
    with pytest.raises(ValidationError):
        RxItem.model_validate({"medication_name": "x", "confidence": "nope"})


@pytest.mark.parametrize("conf", [-0.01, 1.01, float("inf"), float("-inf"), float("nan"), True, False])
def test_rxitem_rejects_out_of_range_and_bool_confidence(conf: object) -> None:
    with pytest.raises(ValidationError):
        RxItem.model_validate({"medication_name": "x", "confidence": conf})


def test_rxitem_accepts_boundaries_and_ignores_extra_fields() -> None:
    low = RxItem.model_validate({"medication_name": "x", "confidence": 0.0, "surprise": 1})
    high = RxItem.model_validate({"medication_name": "  y  ", "confidence": 1.0})
    assert low.confidence == 0.0
    assert high.confidence == 1.0
    assert high.medication_name == "y"
    assert not hasattr(low, "surprise")


def test_rxitem_rejects_unknown_route_and_service_labels() -> None:
    with pytest.raises(ValidationError):
        RxItem.model_validate({"medication_name": "x", "confidence": 0.5, "route": "IM"})
    with pytest.raises(ValidationError):
        RxItem.model_validate(
            {"medication_name": "x", "confidence": 0.5, "implied_service": "LAB_DRAW"}
        )


def test_triage_decision_rejects_bool_confidence() -> None:
    with pytest.raises(ValidationError):
        TriageDecision.model_validate(
            {
                "action": "deliver_now",
                "reason": "ok",
                "confidence": True,
                "item": {"medication_name": "x", "confidence": 0.9},
                "match": {},
            }
        )


# --- extract: empty / unicode / control / malformed ---


def test_extract_none_and_wrong_types_fail_loudly() -> None:
    with pytest.raises(ExtractError, match="must be a string"):
        extract_prescription(None)  # type: ignore[arg-type]
    with pytest.raises(ExtractError, match="must be a string"):
        extract_prescription(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a str"):
        extract_text_offline(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="known_names must be a list"):
        extract_text_offline("Ceftriaxone 1 g IM", known_names="ceftriaxone")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="known_names entries"):
        extract_text_offline("Ceftriaxone 1 g IM", known_names=[1])  # type: ignore[arg-type]


def test_extract_empty_and_whitespace_yields_unknown() -> None:
    for source in ("", "   ", "\n\n\t", "SYNTHETIC\nName: nobody"):
        result = extract_prescription(source)
        assert result.items
        assert result.items[0].medication_name == "unknown"
        assert result.degraded is True


def test_offline_empty_returns_no_items() -> None:
    assert extract_text_offline("") == []
    assert extract_text_offline("   \n  ") == []


def test_unicode_emoji_and_control_characters() -> None:
    text = "Ceftriaxone 1 g IM once daily 😊\n日本語のメモ\nCafé 500 mg oral daily"
    items = extract_text_offline(text, known_names=["ceftriaxone"])
    assert any(i.medication_name.lower() == "ceftriaxone" for i in items)
    control = "Ceftriaxone 1 g IM\x00\x07 once daily"
    items = extract_text_offline(control, known_names=["ceftriaxone"])
    assert items[0].medication_name.lower() == "ceftriaxone"
    assert "\x00" in (items[0].raw_span or "")


def test_mixed_encoding_file_is_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "rx.txt"
    path.write_bytes("Médicament caféine 500 mg PO daily".encode("latin-1"))
    with pytest.raises(ExtractError, match="UTF-8"):
        load_source(str(path))
    with pytest.raises(ExtractError, match="UTF-8"):
        extract_prescription(str(path))


def test_utf8_bom_text_file_loads(tmp_path: Path) -> None:
    path = tmp_path / "rx.txt"
    path.write_bytes("\xef\xbb\xbfCeftriaxone 1 g IM once daily".encode("utf-8"))
    text, image, kind = load_source(str(path))
    assert image is None
    assert kind == "text"
    assert "Ceftriaxone" in text
    assert not text.startswith("\ufeff")


def test_is_image_path_rejects_empty_and_non_files(tmp_path: Path) -> None:
    assert is_image_path("") is False
    assert is_image_path(None) is False  # type: ignore[arg-type]
    assert is_image_path(str(tmp_path / "missing.jpg")) is False
    folder = tmp_path / "photo.jpg"
    folder.mkdir()
    assert is_image_path(str(folder)) is False


@pytest.mark.parametrize(
    "payload",
    [
        "",
        "not json",
        "{",
        '{"items": [}',
        '{"items": [{"medication_name": "x"',
        "```json\n{not json}\n```",
        '{"items": [1, null, "x"]}',
        "[]",
        "null",
        123,
        None,
    ],
)
def test_parse_json_payload_never_raises(payload: object) -> None:
    out = _parse_json_payload(payload)  # type: ignore[arg-type]
    assert isinstance(out, dict)


def test_items_from_malformed_model_json_fall_back_to_unknown() -> None:
    unknown = _items_from_model_json('{"items": [}', fallback_text="rx")
    assert unknown[0].medication_name == "unknown"
    mixed = _items_from_model_json(
        json.dumps(
            {
                "items": [
                    1,
                    None,
                    "skip",
                    {"medication_name": {"nested": True}, "confidence": 0.9},
                    {"medication_name": "ok", "confidence": 0.9, "route": "oral"},
                ]
            }
        ),
        fallback_text="rx",
    )
    names = [i.medication_name for i in mixed]
    assert "ok" in names
    assert "unknown" in names


def test_items_from_json_duplicate_keys_last_wins() -> None:
    raw = '{"items": [{"medication_name": "first", "medication_name": "second", "confidence": 0.9, "route": "oral"}]}'
    items = _items_from_model_json(raw, fallback_text="rx")
    assert items[0].medication_name == "second"


def test_items_missing_fields_and_extra_fields() -> None:
    extra = _items_from_model_json(
        json.dumps(
            {
                "items": [
                    {
                        "medication_name": "amoxicillin",
                        "confidence": 0.8,
                        "route": "oral",
                        "implied_service": "none",
                        "bonus": "ignore me",
                    },
                    {"medication_name": "mystery"},
                ]
            }
        ),
        fallback_text="rx",
    )
    assert extra[0].medication_name == "amoxicillin"
    assert extra[1].confidence == 0.2
    assert "schema" in (extra[1].notes or "").lower()


# --- catalog ---


def test_catalog_rejects_malformed_files(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(CatalogError, match="not found"):
        ServiceCatalog.load(missing)

    truncated = tmp_path / "trunc.json"
    truncated.write_text('{"version": "1", "services": [', encoding="utf-8")
    with pytest.raises(CatalogError, match="not valid JSON"):
        ServiceCatalog.load(truncated)

    array_root = tmp_path / "array.json"
    array_root.write_text("[]", encoding="utf-8")
    with pytest.raises(CatalogError, match="must be an object"):
        ServiceCatalog.load(array_root)

    latin = tmp_path / "latin.json"
    latin.write_bytes('{"version": "1"}'.replace("1", "é").encode("latin-1"))
    with pytest.raises(CatalogError, match="UTF-8"):
        ServiceCatalog.load(latin)


def test_catalog_accepts_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "bom.json"
    body = json.dumps(
        {
            "version": "1",
            "services": [MIN_SERVICE],
            "known_medications": [],
        }
    )
    path.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
    catalog = ServiceCatalog.load(path)
    assert catalog.data.version == "1"


def test_catalog_duplicate_keys_last_wins(tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    path.write_text(
        '{"version": "1", "version": "2", "services": ['
        + json.dumps(MIN_SERVICE)
        + '], "known_medications": []}',
        encoding="utf-8",
    )
    catalog = ServiceCatalog.load(path)
    assert catalog.data.version == "2"


def test_catalog_rejects_duplicate_service_ids(tmp_path: Path) -> None:
    path = _write_catalog(tmp_path / "c.json", services=[MIN_SERVICE, dict(MIN_SERVICE)])
    with pytest.raises(CatalogError, match="Duplicate service id"):
        ServiceCatalog.load(path)


def test_catalog_rejects_duplicate_medication_alias(tmp_path: Path) -> None:
    path = _write_catalog(
        tmp_path / "c.json",
        known_medications=[
            {"name": "amoxicillin", "aliases": ["amox"], "risk_class": "low"},
            {"name": "other", "aliases": ["amox"], "risk_class": "low"},
        ],
    )
    with pytest.raises(CatalogError, match="Duplicate medication"):
        ServiceCatalog.load(path)


def test_catalog_rejects_empty_ids_and_names(tmp_path: Path) -> None:
    empty_id = dict(MIN_SERVICE, id="  ")
    path = _write_catalog(tmp_path / "c.json", services=[empty_id])
    with pytest.raises(CatalogError, match="non-empty"):
        ServiceCatalog.load(path)
    path = _write_catalog(
        tmp_path / "d.json",
        known_medications=[{"name": "   ", "aliases": [], "risk_class": "low"}],
    )
    with pytest.raises(CatalogError, match="non-empty"):
        ServiceCatalog.load(path)


def test_catalog_rejects_missing_and_extra_wrong_schema(tmp_path: Path) -> None:
    path = tmp_path / "partial.json"
    path.write_text(json.dumps({"version": "1", "known_medications": []}), encoding="utf-8")
    with pytest.raises(CatalogError, match="schema"):
        ServiceCatalog.load(path)
    path = _write_catalog(tmp_path / "thresh.json", low_confidence_threshold=1.5)
    with pytest.raises(CatalogError, match="schema"):
        ServiceCatalog.load(path)


def test_lookup_short_alias_is_exact_not_substring(catalog: ServiceCatalog) -> None:
    ns = catalog.lookup_medication("ns")
    assert ns is not None
    assert ns.name == "normal saline"
    assert catalog.lookup_medication("cons") is None
    assert catalog.lookup_medication("ondansetron").name == "ondansetron"
    # "ns" is a substring of ondansetron and insulin; those must not steal the alias.
    insulin = catalog.lookup_medication("insulin")
    assert insulin is not None
    assert insulin.name == "insulin glargine"
    assert catalog.lookup_medication("amin") is None
    assert catalog.lookup_medication("Ceftriaxone sodium").name == "ceftriaxone"
    assert catalog.lookup_medication("  ") is None
    with pytest.raises(TypeError, match="must be a str"):
        catalog.lookup_medication(None)  # type: ignore[arg-type]


def test_norm_collapses_unicode_whitespace() -> None:
    assert _norm("  Ceftriaxone\n\tSodium  ") == "ceftriaxone sodium"


# --- triage boundaries ---


def test_decide_rejects_out_of_range_threshold() -> None:
    with pytest.raises(ValueError, match="low_confidence_threshold"):
        decide(make_item(), make_match(), low_confidence_threshold=1.5)
    with pytest.raises(ValueError, match="low_confidence_threshold"):
        decide(make_item(), make_match(), low_confidence_threshold=-0.1)


def test_decide_all_empty_and_unicode_name() -> None:
    assert decide_all([], []) == []
    item = make_item("セフトリアキソン😊")
    decision = decide(item, make_match(medication_known=True))
    assert decision.action in {Action.DELIVER_NOW, Action.NEEDS_DOCTOR_REVIEW}


def test_confidence_zero_never_delivers() -> None:
    decision = decide(make_item(confidence=0.0), make_match())
    assert decision.action == Action.NEEDS_DOCTOR_REVIEW


def test_confidence_one_can_deliver() -> None:
    decision = decide(make_item(confidence=1.0), make_match())
    assert decision.action == Action.DELIVER_NOW


# --- audit ---


def test_hash_rejects_wrong_types_and_surrogates() -> None:
    with pytest.raises(TypeError, match="hash_text"):
        hash_text(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="hash_bytes"):
        hash_bytes("abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="surrogate"):
        hash_text("\ud800")
    assert hash_text("") == hash_bytes(b"")
    assert hash_text("😊") == hash_text("😊")
    assert len(hash_text("😊")) == 64


def test_read_audit_malformed_and_non_object(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"ok": true}\n{not json\n', encoding="utf-8")
    with pytest.raises(AuditError, match="line 2"):
        read_audit(bad)
    array_line = tmp_path / "array.jsonl"
    array_line.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(AuditError, match="JSON object"):
        read_audit(array_line)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n  \n", encoding="utf-8")
    assert read_audit(empty) == []


def test_read_audit_rejects_binary(tmp_path: Path) -> None:
    path = tmp_path / "bin.jsonl"
    path.write_bytes(bytes(range(256)))
    with pytest.raises(AuditError, match="UTF-8"):
        read_audit(path)


def test_append_audit_type_checks_and_min_max_dates(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="TriageReport"):
        append_audit(None, path=tmp_path / "a.jsonl")  # type: ignore[arg-type]
    item = make_item()
    match = make_match()
    decision = decide(item, match)
    from rxtriage.models import TriageReport

    report = TriageReport(
        input_hash=hash_text("x"),
        model_used="offline-demo",
        timestamp=datetime.min.replace(tzinfo=timezone.utc),
        source_kind="text",
        decisions=[decision],
        summary="s",
        notices=["n"],
    )
    path = tmp_path / "nested" / "audit.jsonl"
    append_audit(report, path=path)
    report.timestamp = datetime.max.replace(tzinfo=timezone.utc)
    append_audit(report, path=path, extra={"k": "v"})
    records = read_audit(path)
    assert len(records) == 2
    assert records[1]["extra"]["k"] == "v"
    with pytest.raises(TypeError, match="extra"):
        append_audit(report, path=path, extra=["nope"])  # type: ignore[arg-type]


def test_audit_roundtrip_unicode_names(tmp_path: Path) -> None:
    from rxtriage.models import TriageReport

    item = make_item("амоксициллин 💊")
    decision = decide(item, make_match())
    report = TriageReport(
        input_hash=hash_text("юникод"),
        model_used="offline-demo",
        timestamp=datetime.now(timezone.utc),
        source_kind="text",
        decisions=[decision],
        summary="s",
    )
    path = tmp_path / "u.jsonl"
    append_audit(report, path=path)
    records = read_audit(path)
    assert "амоксициллин" in records[0]["decisions"][0]["medication_name"]


# --- pipeline / cli ---


def test_run_triage_empty_source_reviews(tmp_path: Path) -> None:
    report = run_triage("", force_offline=True, write_audit=False)
    assert report.decisions
    assert all(d.action != Action.DELIVER_NOW for d in report.decisions)


def test_run_triage_rejects_none_source() -> None:
    with pytest.raises(ExtractError):
        run_triage(None, force_offline=True, write_audit=False)  # type: ignore[arg-type]


def test_build_summary_empty_and_control_chars() -> None:
    empty = build_summary([])
    assert "No items extracted" in empty
    item = make_item("ceftriaxone\n\x00")
    decision = decide(item, make_match())
    text = build_summary([decision])
    assert "ceftriaxone" in text


def test_cli_empty_source_and_bad_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RXTRIAGE_AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    code = main(["run", ""])
    assert code == 0
    latin = tmp_path / "rx.txt"
    latin.write_bytes("café".encode("latin-1"))
    code = main(["run", str(latin)])
    captured = capsys.readouterr()
    assert code == 2
    assert "error:" in captured.err


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "rxtriage" in capsys.readouterr().out
