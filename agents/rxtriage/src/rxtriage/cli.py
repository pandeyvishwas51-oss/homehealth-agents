"""Command line: rxtriage run <text-or-image> | rxtriage demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rxtriage import __version__
from rxtriage.catalog import CatalogError, ServiceCatalog
from rxtriage.extract import ExtractError
from rxtriage.pipeline import run_triage

SAMPLE_NAMES = [
    "01_easy_injection.txt",
    "02_iv_infusion.txt",
    "03_unreadable.txt",
    "04_controlled_drug.txt",
    "05_oral_and_lab.txt",
    "06_unknown_and_chemo.txt",
]


def find_samples_dir() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        Path.cwd() / "samples",
        here.parents[2] / "samples",  # repo root from src/rxtriage
        here.parents[1] / "samples",
        here / "samples",
    ]
    for path in candidates:
        if path.is_dir() and any(path.glob("*.txt")):
            return path
    raise FileNotFoundError(
        "Could not find the samples/ directory. Run from the repo root or reinstall the package."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rxtriage",
        description=(
            "Prescription triage for home healthcare operations. "
            "Decision-support only; a doctor makes every clinical call."
        ),
    )
    parser.add_argument("--version", action="version", version=f"rxtriage {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Triage one prescription (text, .txt path, or image path).")
    run_p.add_argument("source", help="Prescription text, a text file path, or an image path.")
    _add_common(run_p)

    demo_p = sub.add_parser("demo", help="Run the synthetic samples end to end with no API key.")
    _add_common(demo_p)
    return parser


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON instead of the summary.")
    parser.add_argument("--catalog", type=Path, default=None, help="Path to a service_catalog.json file.")
    parser.add_argument(
        "--signoff",
        action="store_true",
        help="Doctor sign-off is already on file for IV/infusion items.",
    )
    parser.add_argument("--audit-log", type=Path, default=None, help="Append-only JSONL audit path.")
    parser.add_argument(
        "--rxsafety",
        action="store_true",
        help="Use rxsafety cited cards when the engine is installed.",
    )
    parser.add_argument(
        "--meds",
        default="",
        help="Comma-separated current medications for rxsafety interaction checks.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        catalog = ServiceCatalog.load(args.catalog)
        if args.command == "demo":
            return _run_demo(args, catalog)
        return _run_one(args, catalog)
    except (CatalogError, ExtractError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run_one(args: argparse.Namespace, catalog: ServiceCatalog) -> int:
    report = run_triage(
        args.source,
        catalog=catalog,
        audit_log=args.audit_log,
        doctor_signoff_present=args.signoff,
        rxsafety=bool(getattr(args, "rxsafety", False)) or None,
        patient_meds=_meds(args),
    )
    _print_report(report, as_json=args.as_json)
    return 0


def _run_demo(args: argparse.Namespace, catalog: ServiceCatalog) -> int:
    samples_dir = find_samples_dir()
    print("rxtriage demo (synthetic data only, offline extractor, no API key)\n")
    for name in SAMPLE_NAMES:
        path = samples_dir / name
        if not path.is_file():
            print(f"skip missing sample: {name}", file=sys.stderr)
            continue
        report = run_triage(
            str(path),
            catalog=catalog,
            audit_log=args.audit_log,
            doctor_signoff_present=args.signoff,
            source_kind_hint="demo",
            force_offline=True,
            rxsafety=bool(getattr(args, "rxsafety", False)) or None,
            patient_meds=_meds(args),
        )
        print("=" * 72)
        print(f"SAMPLE {name}  hash={report.input_hash[:12]}  model={report.model_used}")
        print("=" * 72)
        if args.as_json:
            print(json.dumps(report.model_dump(mode="json"), indent=2))
        else:
            print(report.summary)
        print()
    print("Audit: each run appended a JSONL record (RXTRIAGE_AUDIT_LOG or ~/.rxtriage/audit.jsonl).")
    print("A licensed clinician must make every clinical call.")
    return 0


def _meds(args: argparse.Namespace) -> list[str] | None:
    raw = getattr(args, "meds", "") or ""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    return parts or None


def _print_report(report, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return
    print(report.summary)
    print()
    print(f"model: {report.model_used}  hash: {report.input_hash[:12]}  items: {len(report.decisions)}")
    for notice in report.notices:
        print(notice)
