"""CLI entry points against synthetic samples. No network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dispatch.cli import main, samples_dir
from tests.conftest import SAMPLES


def test_samples_dir_finds_repo_samples():
    assert samples_dir() == SAMPLES
    assert (samples_dir() / "providers.json").is_file()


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


def test_demo_writes_three_audit_lines(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "demo.jsonl"
    code = main(["demo", "--audit", str(audit)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Ops confirmation required" in out
    assert "vis-injection-001" in out
    assert "vis-multi-001" in out
    assert "vis-lapsed-001" in out
    lines = audit.read_text().strip().splitlines()
    assert len(lines) == 3


def test_demo_json(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audit = tmp_path / "demo.jsonl"
    code = main(["demo", "--json", "--audit", str(audit)])
    assert code == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(rows) == 3
    assert rows[0]["request_id"] == "vis-injection-001"


def test_plan_command(tmp_path, capsys):
    audit = tmp_path / "plan.jsonl"
    code = main(
        [
            "plan",
            str(SAMPLES / "visit_injection.json"),
            "--providers",
            str(SAMPLES / "providers.json"),
            "--no-llm",
            "--audit",
            str(audit),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "Asha Kulkarni" in out
    assert "Ops confirmation required" in out
    assert audit.is_file()


def test_plan_json(tmp_path, capsys):
    code = main(
        [
            "plan",
            str(SAMPLES / "visit_multi.json"),
            "--providers",
            str(SAMPLES / "providers.json"),
            "--no-llm",
            "--json",
            "--audit",
            str(tmp_path / "a.jsonl"),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    ids = {member["provider_id"] for member in payload["recommended"]}
    assert ids == {"prov-asha", "prov-leena"}


def test_plan_missing_providers(tmp_path, capsys):
    request = tmp_path / "req.json"
    request.write_text((SAMPLES / "visit_injection.json").read_text())
    code = main(["plan", str(request), "--no-llm"])
    assert code == 2
    err = capsys.readouterr().err
    assert "providers" in err


def test_plan_uses_sidecar_providers(tmp_path, capsys):
    (tmp_path / "providers.json").write_text((SAMPLES / "providers.json").read_text())
    (tmp_path / "visit.json").write_text((SAMPLES / "visit_injection.json").read_text())
    code = main(
        [
            "plan",
            str(tmp_path / "visit.json"),
            "--no-llm",
            "--audit",
            str(tmp_path / "a.jsonl"),
        ]
    )
    assert code == 0
    assert "Asha Kulkarni" in capsys.readouterr().out


def test_plan_bad_file(capsys, tmp_path):
    missing = tmp_path / "nope.json"
    code = main(["plan", str(missing), "--providers", str(SAMPLES / "providers.json")])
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
    sys.argv = ["dispatch", "--version"]
    try:
        with pytest.raises(SystemExit) as exited:
            runpy.run_module("dispatch", run_name="__main__")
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
                str(Path(__file__).resolve().parents[1] / "src" / "dispatch" / "cli.py"),
                run_name="__main__",
            )
        assert exited.value.code == 0
    finally:
        sys.argv = old
    assert "0.1.0" in capsys.readouterr().out


def test_load_providers_list_and_wrapped_request(tmp_path, capsys):
    from dispatch.cli import load_providers, load_request

    roster = json.loads((SAMPLES / "providers.json").read_text())
    listed = tmp_path / "listed.json"
    listed.write_text(json.dumps(roster["providers"]))
    assert len(load_providers(listed)) == 8

    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(
        json.dumps({"request": json.loads((SAMPLES / "visit_injection.json").read_text())})
    )
    assert load_request(wrapped).id == "vis-injection-001"


def test_load_rejects_wrong_shapes(tmp_path):
    from dispatch.cli import load_json, load_providers, load_request

    listed_request = tmp_path / "arr.json"
    listed_request.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        load_request(listed_request)

    obj = tmp_path / "obj.json"
    obj.write_text("{}")
    with pytest.raises(ValueError, match="providers"):
        load_providers(obj)

    scalar = tmp_path / "scalar.json"
    scalar.write_text("1")
    with pytest.raises(ValueError, match="JSON object or list"):
        load_json(scalar)
