"""CLI entry points against synthetic samples. No network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from carenote.cli import main, samples_dir
from tests.conftest import SAMPLES


def test_samples_dir_finds_repo_samples():
    assert samples_dir() == SAMPLES
    assert (samples_dir() / "visit_injection.json").is_file()


def test_samples_dir_falls_back_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "samples").mkdir()
    fake_module = tmp_path / "deep" / "a" / "b" / "cli.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("")
    assert samples_dir(module_file=fake_module) == tmp_path / "samples"


def test_samples_dir_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_module = tmp_path / "deep" / "a" / "b" / "cli.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("")
    with pytest.raises(FileNotFoundError):
        samples_dir(module_file=fake_module)


def test_demo_writes_four_audit_lines(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "demo.jsonl"
    code = main(["demo", "--audit", str(audit)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Every record is unsigned" in out
    assert "vis-inject-001" in out
    assert "vis-wound-002" in out
    assert "vis-vitals-003" in out
    assert "vis-nurse-004" in out
    assert "missing_required" in out
    assert "out_of_range" in out
    lines = audit.read_text().strip().splitlines()
    assert len(lines) == 4


def test_demo_json(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "demo.jsonl"
    code = main(["demo", "--json", "--audit", str(audit)])
    assert code == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(rows) == 4
    assert rows[0]["visit_id"] == "vis-inject-001"
    assert all(row["status"] == "unsigned" for row in rows)


def test_draft_command(tmp_path, capsys):
    audit = tmp_path / "draft.jsonl"
    code = main(
        [
            "draft",
            str(SAMPLES / "visit_injection.json"),
            "--no-llm",
            "--audit",
            str(audit),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Patient-A12" in out
    assert "Status: unsigned" in out
    assert "insulin lispro" in out
    assert audit.is_file()


def test_draft_json(tmp_path, capsys):
    code = main(
        [
            "draft",
            str(SAMPLES / "visit_vitals_high.json"),
            "--no-llm",
            "--json",
            "--audit",
            str(tmp_path / "a.jsonl"),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["visit_id"] == "vis-vitals-003"
    assert payload["status"] == "unsigned"
    fields = {flag["field"] for flag in payload["review_flags"]}
    assert "systolic_mmhg" in fields


def test_draft_wrapped_visit(tmp_path, capsys):
    wrapped = tmp_path / "wrapped.json"
    inner = json.loads((SAMPLES / "visit_injection.json").read_text())
    wrapped.write_text(json.dumps({"visit": inner}))
    code = main(
        [
            "draft",
            str(wrapped),
            "--no-llm",
            "--json",
            "--audit",
            str(tmp_path / "a.jsonl"),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["visit_id"] == "vis-inject-001"


def test_draft_bad_file(capsys, tmp_path):
    missing = tmp_path / "nope.json"
    code = main(["draft", str(missing), "--no-llm"])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_draft_invalid_visit(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"id": "vis-x", "patient_ref": "Jane Doe"}))
    code = main(["draft", str(bad), "--no-llm"])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as exited:
        main(["--version"])
    assert exited.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


def test_module_entrypoint(capsys):
    import runpy
    import sys

    old = sys.argv
    sys.argv = ["carenote", "--version"]
    try:
        with pytest.raises(SystemExit) as exited:
            runpy.run_module("carenote", run_name="__main__")
        assert exited.value.code == 0
    finally:
        sys.argv = old
    assert "0.1.0" in capsys.readouterr().out


def test_cli_file_as_main(capsys):
    import runpy
    import sys

    old = sys.argv
    sys.argv = ["cli.py", "--version"]
    try:
        with pytest.raises(SystemExit) as exited:
            runpy.run_path(
                str(Path(__file__).resolve().parents[1] / "src" / "carenote" / "cli.py"),
                run_name="__main__",
            )
        assert exited.value.code == 0
    finally:
        sys.argv = old
    assert "0.1.0" in capsys.readouterr().out


def test_load_rejects_wrong_shapes(tmp_path):
    from carenote.cli import load_json, load_visit

    listed = tmp_path / "arr.json"
    listed.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        load_visit(listed)

    scalar = tmp_path / "scalar.json"
    scalar.write_text("1")
    with pytest.raises(ValueError, match="JSON object or list"):
        load_json(scalar)
