import json
from datetime import datetime, timezone
from pathlib import Path

from grow.agent import draft_message
from grow.audit import append_record, audit_record, log_draft, utc_now
from grow.models import OutreachKind, Segment
from helpers import make_patient


def test_append_record_is_append_only(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "audit.jsonl"
    append_record(path, {"n": 1})
    append_record(path, {"n": 2})
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert [json.loads(line)["n"] for line in lines] == [1, 2]


def test_log_draft_writes_inputs_segment_reason_model(tmp_path: Path, config) -> None:
    patient = make_patient("P-L", days=40, visits=8, area="Northgate")
    draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=False)
    stamped = datetime(2026, 8, 22, 10, 0, tzinfo=timezone.utc)
    path = tmp_path / "audit.jsonl"
    written = log_draft(path, patient, Segment.LAPSING, draft, timestamp=stamped)
    assert written["timestamp"] == "2026-08-22T10:00:00+00:00"
    assert written["patient_id"] == "P-L"
    assert written["segment"] == "lapsing"
    assert written["kind"] == "reactivation"
    assert written["draft"] == draft.body
    assert written["reason"] == draft.reason
    assert written["model"] == "template"
    assert written["inputs"]["opted_in"] is True
    assert written["inputs"]["area"] == "Northgate"
    payload = json.loads(path.read_text(encoding="utf-8").strip())
    assert payload == written
    assert audit_record(patient, Segment.LAPSING, draft, timestamp=stamped) == written


def test_utc_now_is_timezone_aware() -> None:
    now = utc_now()
    assert now.tzinfo is not None
