"""CLI entry points against synthetic samples. No network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from workforce.cli import main, samples_dir
from tests.conftest import SAMPLES


def test_samples_dir_finds_repo_samples():
    assert samples_dir() == SAMPLES
    assert (samples_dir() / "input.json").is_file()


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


def test_demo_writes_audit_and_flags(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "demo.jsonl"
    code = main(["demo", "--audit", str(audit)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Ops confirmation required" in out
    assert "Asha Kulkarni" in out
    assert "Tara Bedi" in out
    assert "Vikram Nanda" in out
    assert "Leena DSouza" in out
    assert "No roster is committed" in out
    lines = audit.read_text().strip().splitlines()
    assert len(lines) == 1


def test_demo_json(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "demo.jsonl"
    code = main(["demo", "--json", "--audit", str(audit)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["needs_ops_confirmation"] is True
    assert payload["as_of"] == "2026-08-22"
    assert payload["coverage"]


def test_plan_command(tmp_path, capsys):
    audit = tmp_path / "plan.jsonl"
    code = main(
        [
            "plan",
            str(SAMPLES / "input.json"),
            "--no-llm",
            "--audit",
            str(audit),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Workforce plan as of 2026-08-22" in out
    assert "understaffed" in out
    assert "expired" in out
    assert audit.is_file()


def test_plan_json(tmp_path, capsys):
    code = main(
        [
            "plan",
            str(SAMPLES / "input.json"),
            "--no-llm",
            "--json",
            "--audit",
            str(tmp_path / "a.jsonl"),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    ids = {flag["provider_id"] for flag in payload["compliance"]}
    assert "prov-tara" in ids
    assert "prov-farid" in ids


def test_plan_bad_file(capsys, tmp_path):
    missing = tmp_path / "nope.json"
    code = main(["plan", str(missing)])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_plan_invalid_json_object(tmp_path, capsys):
    listed = tmp_path / "listed.json"
    listed.write_text("[]")
    code = main(["plan", str(listed), "--no-llm"])
    assert code == 1
    assert "JSON object" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as exited:
        main(["--version"])
    assert exited.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


def test_module_entrypoint(capsys):
    import runpy
    import sys

    old = sys.argv
    sys.argv = ["workforce", "--version"]
    try:
        with pytest.raises(SystemExit) as exited:
            runpy.run_module("workforce", run_name="__main__")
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
                str(Path(__file__).resolve().parents[1] / "src" / "workforce" / "cli.py"),
                run_name="__main__",
            )
        assert exited.value.code == 0
    finally:
        sys.argv = old
    assert "0.1.0" in capsys.readouterr().out


def test_load_intake_wrapped_and_rejects(tmp_path):
    from workforce.cli import load_intake, load_json

    wrapped = tmp_path / "wrapped.json"
    inner = json.loads((SAMPLES / "input.json").read_text())
    wrapped.write_text(json.dumps({"intake": inner}))
    assert load_intake(wrapped).as_of.isoformat() == "2026-08-22"

    listed = tmp_path / "arr.json"
    listed.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        load_intake(listed)

    scalar = tmp_path / "scalar.json"
    scalar.write_text("1")
    with pytest.raises(ValueError, match="JSON object or list"):
        load_json(scalar)


def test_plan_validation_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"as_of": "2026-08-22", "providers": [], "forecast": {}}))
    code = main(["plan", str(bad), "--no-llm"])
    assert code == 1
    assert "error:" in capsys.readouterr().err
