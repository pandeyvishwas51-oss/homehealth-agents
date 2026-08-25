"""CLI: carenote draft <visit.json> and carenote demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from carenote import __version__
from carenote.agent import run
from carenote.audit import default_audit_path
from carenote.models import Visit

SAMPLE_VISITS = (
    "visit_injection.json",
    "visit_wound_missing.json",
    "visit_vitals_high.json",
    "visit_notes_parse.json",
)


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


def load_json(path: Path):
    with path.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, (dict, list)):
        raise ValueError(f"{path} must contain JSON object or list")
    return data


def load_visit(path: Path) -> Visit:
    payload = load_json(path)
    if isinstance(payload, list):
        raise ValueError("visit file must be a JSON object")
    body = payload.get("visit", payload)
    if not isinstance(body, dict):
        raise ValueError("visit file must be a JSON object")
    return Visit.model_validate(body)


def _print_record(record, as_json: bool) -> None:
    if as_json:
        print(record.model_dump_json(indent=2))
        return
    print(record.to_summary())


def cmd_draft(args: argparse.Namespace) -> int:
    visit = load_visit(Path(args.visit))
    audit_path = Path(args.audit) if args.audit else default_audit_path()
    record = run(
        visit,
        use_llm=not args.no_llm,
        model=args.model,
        audit_path=audit_path,
    )
    _print_record(record, args.json)
    if not args.json:
        print(f"\nAudit: appended {audit_path}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    root = samples_dir()
    audit_path = Path(args.audit) if args.audit else default_audit_path()
    if not args.json:
        print("carenote demo (synthetic data, no API key)")
        print(
            "Every record is unsigned. A licensed clinician must review "
            "before it is valid. Nothing is sent."
        )
        print("")
    for name in SAMPLE_VISITS:
        visit = load_visit(root / name)
        record = run(
            visit,
            use_llm=False,
            audit_path=audit_path,
        )
        if args.json:
            print(record.model_dump_json())
        else:
            print("=" * 72)
            print(record.to_summary())
            print("")
    if not args.json:
        print(f"Audit: appended {audit_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="carenote",
        description=(
            "Draft a home healthcare visit record and a post-visit check-in. "
            "Decision support only; a clinician must review and sign."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"carenote {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    draft = sub.add_parser("draft", help="draft from a Visit JSON file")
    draft.add_argument("visit", help="path to Visit JSON")
    draft.add_argument("--json", action="store_true", help="print VisitRecord JSON")
    draft.add_argument(
        "--no-llm",
        action="store_true",
        help="skip LiteLLM even if an API key is set",
    )
    draft.add_argument("--model", help="LiteLLM model id, for example xai/grok-4.6")
    draft.add_argument("--audit", help="JSONL audit path")
    draft.set_defaults(func=cmd_draft)

    demo = sub.add_parser("demo", help="run synthetic visits with no API key")
    demo.add_argument("--json", action="store_true", help="print one JSON record per line")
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
