"""CLI: dispatch plan <request.json> and dispatch demo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dispatch import __version__
from dispatch.agent import run
from dispatch.audit import default_audit_path
from dispatch.models import Provider, VisitRequest

SAMPLE_VISITS = (
    "visit_injection.json",
    "visit_multi.json",
    "visit_lapsed.json",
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


def _reject_duplicate_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ValueError(f"duplicate JSON key: {key}")
        seen[key] = value
    return seen


def load_json(path: Path):
    try:
        with path.open(encoding="utf-8-sig") as handle:
            data = json.load(handle, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON in {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"cannot decode {path} as UTF-8") from exc
    if not isinstance(data, (dict, list)):
        raise ValueError(f"{path} must contain JSON object or list")
    return data


def load_request(path: Path) -> VisitRequest:
    payload = load_json(path)
    if isinstance(payload, list):
        raise ValueError("request file must be a JSON object")
    body = payload.get("request", payload)
    if not isinstance(body, dict):
        raise ValueError("request file must be a JSON object")
    return VisitRequest.model_validate(body)


def load_providers(path: Path) -> list[Provider]:
    payload = load_json(path)
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict) and "providers" in payload:
        rows = payload["providers"]
    else:
        raise ValueError("providers file must be a list or an object with providers")
    if not isinstance(rows, list):
        raise ValueError("providers must be a JSON list")
    return [Provider.model_validate(row) for row in rows]


def _print_plan(plan, as_json: bool) -> None:
    if as_json:
        print(plan.model_dump_json(indent=2))
        return
    print(plan.to_summary())


def cmd_plan(args: argparse.Namespace) -> int:
    request_path = Path(args.request)
    request = load_request(request_path)
    if args.providers:
        providers = load_providers(Path(args.providers))
    else:
        sidecar = request_path.parent / "providers.json"
        if not sidecar.is_file():
            print(
                "error: pass --providers or put providers.json next to the request",
                file=sys.stderr,
            )
            return 2
        providers = load_providers(sidecar)
    audit_path = Path(args.audit) if args.audit else default_audit_path()
    plan = run(
        request,
        providers,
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
    providers = load_providers(root / "providers.json")
    audit_path = Path(args.audit) if args.audit else default_audit_path()
    if not args.json:
        print("dispatch demo (synthetic data, no API key)")
        print("Ops confirmation required for every plan. Nothing is booked.")
        print(f"Providers: {len(providers)} from {root / 'providers.json'}")
        print("")
    for name in SAMPLE_VISITS:
        request = load_request(root / name)
        plan = run(
            request,
            providers,
            use_llm=False,
            audit_path=audit_path,
        )
        if args.json:
            print(plan.model_dump_json())
        else:
            print("=" * 72)
            print(plan.to_summary())
            print("")
    if not args.json:
        print(f"Audit: appended {audit_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dispatch",
        description=(
            "Recommend a home healthcare provider or team. "
            "Decision support only; ops must confirm."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"dispatch {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="score a visit request JSON file")
    plan.add_argument("request", help="path to VisitRequest JSON")
    plan.add_argument(
        "--providers",
        help="path to providers JSON (default: providers.json next to the request)",
    )
    plan.add_argument("--json", action="store_true", help="print DispatchPlan JSON")
    plan.add_argument(
        "--no-llm",
        action="store_true",
        help="skip LiteLLM even if an API key is set",
    )
    plan.add_argument("--model", help="LiteLLM model id, for example xai/grok-4.6")
    plan.add_argument("--audit", help="JSONL audit path")
    plan.set_defaults(func=cmd_plan)

    demo = sub.add_parser("demo", help="run synthetic visits with no API key")
    demo.add_argument("--json", action="store_true", help="print one JSON plan per line")
    demo.add_argument("--audit", help="JSONL audit path")
    demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
