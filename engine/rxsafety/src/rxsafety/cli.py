"""CLI: rxsafety card | triage | demo | heal-demo | health | serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rxsafety import __version__
from rxsafety.engine import SAMPLE_DRUGS, SafetyEngine
from rxsafety.models import DISCLAIMER
from rxsafety.sources.base import SourceError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rxsafety",
        description=(
            "Self-healing drug-safety engine. Information tooling, not a medical device. "
            "A clinician makes every clinical call."
        ),
    )
    parser.add_argument("--version", action="version", version=f"rxsafety {__version__}")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fetch public APIs instead of recorded fixtures. Off by default.",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Versioned store directory.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print JSON.")
    sub = parser.add_subparsers(dest="command", required=True)

    card_p = sub.add_parser("card", help="Build a cited DrugSafetyCard for one drug.")
    card_p.add_argument("drug")

    triage_p = sub.add_parser("triage", help="Home-care routing for a JSON file or a drug name.")
    triage_p.add_argument("source", help="JSON file path or a drug name.")
    triage_p.add_argument("--meds", default="", help="Comma-separated current medications.")

    sub.add_parser("demo", help="Replay cards for the six fixture drugs. Offline.")
    sub.add_parser("heal-demo", help="Run the detect -> repair -> validate -> swap demo. Offline.")
    sub.add_parser("health", help="Source and extractor health on the warfarin canary.")

    serve_p = sub.add_parser("serve", help="Run the FastAPI console (API + web page).")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return _serve(args)
        live = bool(args.live) if args.command not in {"demo", "heal-demo"} else False
        if args.command in {"demo", "heal-demo"}:
            live = False
        engine = SafetyEngine(live=live, data_dir=args.data_dir)
        if args.command == "card":
            return _print(engine.card(args.drug).to_dict(), args.as_json, kind="card")
        if args.command == "triage":
            return _triage(engine, args)
        if args.command == "demo":
            return _demo(engine, args.as_json)
        if args.command == "heal-demo":
            return _heal_demo(engine, args.as_json)
        if args.command == "health":
            return _print(engine.health(), args.as_json, kind="health")
        parser.error(f"unknown command {args.command}")
        return 2
    except (SourceError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _triage(engine: SafetyEngine, args: argparse.Namespace) -> int:
    source = args.source
    path = Path(source)
    meds = [part.strip() for part in args.meds.split(",") if part.strip()]
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("Triage file must be a JSON object.")
        report = engine.triage(
            drug=payload.get("drug"),
            drugs=payload.get("drugs"),
            prescription=payload.get("prescription"),
            patient_meds=payload.get("patient_meds") or meds,
        )
    else:
        report = engine.triage(drug=source, patient_meds=meds)
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(report.summary)
    return 0


def _demo(engine: SafetyEngine, as_json: bool) -> int:
    cards = [engine.card(name) for name in SAMPLE_DRUGS]
    if as_json:
        print(json.dumps([c.to_dict() for c in cards], indent=2))
        return 0
    print("rxsafety demo (recorded fixtures, no network, no API key)\n")
    print(DISCLAIMER)
    print()
    for card in cards:
        level = card.home_care_suitability.level.value
        boxed = "boxed warning" if card.boxed_warning.present else "no boxed warning"
        print(
            f"- {card.name}  rxcui={card.rxcui or '-'}  "
            f"{level}  {boxed}  recalls={len(card.recalls)}  v={card.knowledge_version}"
        )
        print(f"    cite: {card.administration.cite.url}")
    print()
    print("Every fact above cites FDA or NIH public data. A clinician makes the call.")
    return 0


def _heal_demo(engine: SafetyEngine, as_json: bool) -> int:
    result = engine.heal_demo()
    if as_json:
        print(json.dumps(result, indent=2, default=str))
        return 0
    print("rxsafety heal-demo (offline, renamed openFDA key on warfarin)\n")
    print(DISCLAIMER)
    print()
    for step in result.get("steps") or []:
        flag = "ok" if step.get("ok") else "break"
        print(f"[{flag}] {step.get('stage')}")
    old_loc = (result.get("old_config") or {}).get("locator")
    new_loc = (result.get("new_config") or {}).get("locator")
    print()
    if result.get("healed"):
        print(f"Healed: locator {old_loc!r} -> {new_loc!r}")
    elif result.get("escalated"):
        print("Escalated: repair did not pass golden validation. No extractor was swapped.")
    else:
        print("Heal demo did not complete.")
    return 0 if result.get("healed") or result.get("escalated") else 1


def _print(payload: dict, as_json: bool, *, kind: str) -> int:
    if as_json or kind != "card":
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print(f"{payload.get('name')}  rxcui={payload.get('rxcui')}  via {payload.get('resolved_from')}")
    boxed = payload.get("boxed_warning") or {}
    print(f"boxed_warning: {boxed.get('present')}")
    home = payload.get("home_care_suitability") or {}
    print(f"home_care_suitability: {home.get('level')}")
    for reason in home.get("reasons") or []:
        print(f"  - {reason}")
    print()
    print(DISCLAIMER)
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from rxsafety.api import create_app, reset_engine

    reset_engine()
    app = create_app(data_path=args.data_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0
