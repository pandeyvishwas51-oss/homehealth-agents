"""CLI: workforce plan <input.json> and workforce demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from workforce import __version__
from workforce.agent import run
from workforce.audit import default_audit_path
from workforce.models import WorkforceIntake

SAMPLE_INPUT = "input.json"


def samples_dir(*, module_file: Path | None = None) -> Path:
    here = (module_file or Path(__file__)).resolve()
    candidates = [
        here.parents[2] / "samples",
        Path.cwd() / "samples",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("samples/ directory not found")


def _object_pairs_no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def load_json(path: Path):
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not valid UTF-8") from exc
    try:
        data = json.loads(raw, object_pairs_hook=_object_pairs_no_duplicates)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, (dict, list)):
        raise ValueError(f"{path} must contain JSON object or list")
    return data


def load_intake(path: Path) -> WorkforceIntake:
    payload = load_json(path)
    if isinstance(payload, list):
        raise ValueError("intake file must be a JSON object")
    body = payload.get("intake", payload)
    if not isinstance(body, dict):
        raise ValueError("intake file must be a JSON object")
    return WorkforceIntake.model_validate(body)


def _print_plan(plan, as_json: bool) -> None:
    if as_json:
        print(plan.model_dump_json(indent=2))
        return
    print(plan.to_summary())


def cmd_plan(args: argparse.Namespace) -> int:
    intake = load_intake(Path(args.input))
    audit_path = Path(args.audit) if args.audit else default_audit_path()
    plan = run(
        intake,
        use_llm=not args.no_llm,
        model=args.model,
        audit_path=audit_path,
    )
    _print_plan(plan, args.json)
    if not args.json:
        print(f"\nAudit: appended {audit_path}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    root = samples_dir()
    intake = load_intake(root / SAMPLE_INPUT)
    audit_path = Path(args.audit) if args.audit else default_audit_path()
    if not args.json:
        print("workforce demo (synthetic data, no API key)")
        print("Ops confirmation required. No roster is committed. No message is sent.")
        print(f"Providers: {len(intake.providers)} from {root / SAMPLE_INPUT}")
        print("")
    plan = run(
        intake,
        use_llm=False,
        audit_path=audit_path,
    )
    _print_plan(plan, args.json)
    if not args.json:
        print(f"\nAudit: appended {audit_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="workforce",
        description=(
            "Recommend a home healthcare staffing plan. "
            "Decision support only; ops must confirm."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"workforce {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="plan from a WorkforceIntake JSON file")
    plan.add_argument("input", help="path to intake JSON (providers + forecast)")
    plan.add_argument("--json", action="store_true", help="print WorkforcePlan JSON")
    plan.add_argument(
        "--no-llm",
        action="store_true",
        help="skip LiteLLM even if an API key is set",
    )
    plan.add_argument("--model", help="LiteLLM model id, for example xai/grok-4.6")
    plan.add_argument("--audit", help="JSONL audit path")
    plan.set_defaults(func=cmd_plan)

    demo = sub.add_parser("demo", help="run synthetic intake with no API key")
    demo.add_argument("--json", action="store_true", help="print WorkforcePlan JSON")
    demo.add_argument("--audit", help="JSONL audit path")
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
