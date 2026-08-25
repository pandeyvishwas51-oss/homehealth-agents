import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from grow import __version__
from grow.cli import (
    DEMO_AS_OF,
    build_parser,
    format_summary,
    load_intake,
    main,
    sample_patients_path,
)
from grow.models import DraftedMessage, GrowthPlan, OutreachKind
from grow.segmenting import build_plan
from helpers import make_patient


def test_load_intake_list_and_object(tmp_path: Path) -> None:
    row = {
        "id": "P-1",
        "last_visit": "2026-08-01",
        "visit_count": 4,
        "service_types": ["nursing"],
        "area": "Harbourview",
        "opted_in": True,
    }
    listed = tmp_path / "list.json"
    listed.write_text(json.dumps([row]), encoding="utf-8")
    patients, as_of = load_intake(listed)
    assert as_of is None
    assert patients[0].id == "P-1"

    wrapped = tmp_path / "obj.json"
    wrapped.write_text(
        json.dumps({"as_of": "2026-08-22", "patients": [row]}),
        encoding="utf-8",
    )
    patients, as_of = load_intake(wrapped)
    assert as_of == date(2026, 8, 22)
    assert len(patients) == 1


def test_load_intake_object_without_as_of(tmp_path: Path) -> None:
    row = {
        "id": "P-1",
        "last_visit": "2026-08-01",
        "visit_count": 4,
        "service_types": ["nursing"],
        "area": "Harbourview",
        "opted_in": True,
    }
    path = tmp_path / "obj.json"
    path.write_text(json.dumps({"patients": [row]}), encoding="utf-8")
    patients, as_of = load_intake(path)
    assert as_of is None
    assert patients[0].id == "P-1"


def test_load_intake_rejects_empty_and_bad_shape(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="no patients"):
        load_intake(empty)

    bad = tmp_path / "bad.json"
    bad.write_text("1", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        load_intake(bad)


def test_format_summary_includes_consent_and_drafts(config) -> None:
    patients = [
        make_patient("P-ACT", days=5, visits=8, satisfaction=4.7),
        make_patient("P-NO", days=5, visits=8, satisfaction=4.9, opted_in=False),
        make_patient("P-LAP", days=40, visits=9),
    ]
    plan = build_plan(patients, config)
    text = format_summary(plan)
    assert "excluded ids: P-NO" in text
    assert "P-LAP" in text
    assert "P-ACT" in text
    assert "Drafts (not sent)" in text


def test_format_summary_empty_outreach(config) -> None:
    plan = build_plan([make_patient("P-NEW", days=2, visits=1)], config)
    text = format_summary(plan)
    assert "Reactivation (ranked, opted-in lapsing and churned only)" in text
    assert "Referral candidates (active, satisfied, opted in)" in text


def test_format_summary_multiline_draft() -> None:
    plan = GrowthPlan(
        as_of=date(2026, 8, 22),
        generated_at=datetime(2026, 8, 22, tzinfo=timezone.utc),
        windows={"active_days": 30},
        counts={"total": 1, "opted_in": 1, "excluded_from_outreach": 0},
        segments={"active": [], "lapsing": [], "churned": [], "new": []},
        reactivation=[],
        referrals=[],
        drafts=[
            DraftedMessage(
                patient_id="P-1",
                kind=OutreachKind.REFERRAL,
                body="Hello.\nSecond line.",
                source="template",
                model="template",
                stop_reason="template",
                reason="no_llm_key_or_disabled",
            )
        ],
        excluded_from_outreach=[],
    )
    text = format_summary(plan)
    assert "Second line." in text
    assert "P-1" in text


def test_main_demo_writes_json_and_audit(tmp_path: Path, capsys) -> None:
    out = tmp_path / "plan.json"
    audit = tmp_path / "audit.jsonl"
    code = main(["demo", "--out", str(out), "--audit", str(audit)])
    assert code == 0
    captured = capsys.readouterr()
    assert "Prototype" in captured.out
    assert "P-1003" in captured.out
    assert "excluded" in captured.out
    plan = json.loads(out.read_text(encoding="utf-8"))
    outreach = {row["patient_id"] for row in plan["reactivation"]} | {
        row["patient_id"] for row in plan["referrals"]
    }
    assert "P-1003" not in outreach
    assert audit.is_file()
    assert plan["as_of"] == DEMO_AS_OF.isoformat()


def test_main_plan_uses_file_as_of(tmp_path: Path, capsys) -> None:
    src = Path(__file__).resolve().parents[1] / "samples" / "patients.json"
    out = tmp_path / "plan.json"
    audit = tmp_path / "audit.jsonl"
    code = main(["plan", str(src), "--out", str(out), "--audit", str(audit), "--no-llm"])
    assert code == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert plan["as_of"] == "2026-08-22"
    assert "LLM: off" in capsys.readouterr().out


def test_main_plan_honors_as_of_flag(tmp_path: Path) -> None:
    src = tmp_path / "one.json"
    src.write_text(
        json.dumps(
            [
                {
                    "id": "P-1",
                    "last_visit": "2026-01-01",
                    "visit_count": 5,
                    "service_types": ["nursing"],
                    "area": "Harbourview",
                    "opted_in": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    out = tmp_path / "plan.json"
    audit = tmp_path / "audit.jsonl"
    code = main(
        [
            "plan",
            str(src),
            "--as-of",
            "2026-01-10",
            "--out",
            str(out),
            "--audit",
            str(audit),
            "--no-llm",
        ]
    )
    assert code == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert plan["as_of"] == "2026-01-10"
    assert plan["segments"]["active"] == ["P-1"]


def test_main_plan_defaults_as_of_to_today(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "one.json"
    src.write_text(
        json.dumps(
            [
                {
                    "id": "P-1",
                    "last_visit": "2026-08-01",
                    "visit_count": 5,
                    "service_types": ["nursing"],
                    "area": "Harbourview",
                    "opted_in": True,
                }
            ]
        ),
        encoding="utf-8",
    )

    class FakeDate(date):
        @classmethod
        def today(cls) -> date:
            return date(2026, 8, 5)

    monkeypatch.setattr("grow.cli.date", FakeDate)
    out = tmp_path / "plan.json"
    code = main(
        ["plan", str(src), "--out", str(out), "--audit", str(tmp_path / "a.jsonl"), "--no-llm"]
    )
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["as_of"] == "2026-08-05"


def test_sample_patients_path_finds_repo_file() -> None:
    path = sample_patients_path()
    assert path.name == "patients.json"
    assert path.is_file()


def test_sample_patients_path_missing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)

    def fake_root() -> Path:
        return tmp_path

    monkeypatch.setattr("grow.cli._repo_root", fake_root)
    with pytest.raises(FileNotFoundError):
        sample_patients_path()


def test_parser_and_version() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--version"])
    assert __version__ == "0.1.0"


def test_main_version(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


def test_run_reports_llm_model(monkeypatch, capsys, tmp_path: Path, roster) -> None:
    from grow.cli import run
    from grow.segmenting import SegmentConfig
    from helpers import AS_OF

    plan = build_plan(roster, SegmentConfig(as_of=AS_OF))
    monkeypatch.setattr("grow.cli.generate_plan", lambda *args, **kwargs: plan)
    run(
        roster,
        AS_OF,
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
        out_path=None,
    )
    assert "LLM model:" in capsys.readouterr().out


def test_sample_patients_path_prefers_cwd(tmp_path: Path, monkeypatch) -> None:
    samples = tmp_path / "samples"
    samples.mkdir()
    target = samples / "patients.json"
    target.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert sample_patients_path() == target


def test_demo_as_of_override(tmp_path: Path) -> None:
    out = tmp_path / "plan.json"
    code = main(
        [
            "demo",
            "--as-of",
            "2026-08-22",
            "--out",
            str(out),
            "--audit",
            str(tmp_path / "a.jsonl"),
        ]
    )
    assert code == 0
