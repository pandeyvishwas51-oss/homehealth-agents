"""Command line: grow plan, grow demo. Drafts only. Nothing is sent."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from grow import __version__
from grow.agent import generate_plan, has_llm_credentials, resolve_model
from grow.audit import DEFAULT_AUDIT_PATH
from grow.models import GrowthPlan, Patient
from grow.segmenting import SegmentConfig, require_unique_patient_ids

DEMO_AS_OF = date(2026, 8, 22)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def sample_patients_path() -> Path:
    candidates = [
        Path.cwd() / "samples" / "patients.json",
        _repo_root() / "samples" / "patients.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not find samples/patients.json. Run from the repo root or pass a file to `grow plan`."
    )


def load_intake(path: Path) -> tuple[list[Patient], date | None]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Patient file is not valid UTF-8: {path}") from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Patient file is not valid JSON: {exc.msg} (line {exc.lineno})"
        ) from exc

    as_of: date | None = None
    rows: list[object]
    if isinstance(raw, dict):
        raw_as_of = raw.get("as_of")
        if raw_as_of:
            try:
                as_of = date.fromisoformat(str(raw_as_of).strip())
            except ValueError as exc:
                raise ValueError(f"Invalid as_of date: {raw_as_of!r}") from exc
        patients_raw = raw.get("patients", [])
        if not isinstance(patients_raw, list):
            raise ValueError("Patient file 'patients' must be a JSON array.")
        rows = patients_raw
    elif isinstance(raw, list):
        rows = raw
    else:
        raise ValueError("Patient file must be a JSON list or an object with a patients array.")

    patients: list[Patient] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"Invalid patient at index {index}: expected an object, got {type(row).__name__}."
            )
        try:
            patients.append(Patient.model_validate(row))
        except ValidationError as exc:
            raise ValueError(f"Invalid patient at index {index}: {exc}") from exc
    if not patients:
        raise ValueError("Patient file contains no patients.")
    require_unique_patient_ids(patients)
    return patients, as_of


def format_summary(plan: GrowthPlan) -> str:
    lines: list[str] = []
    lines.append(f"grow plan  as of {plan.as_of.isoformat()}  (v{__version__})")
    lines.append("Prototype. Drafts only. The team reviews and sends every message.")
    lines.append("")
    lines.append(
        "Patients: {total}  opted in: {opted_in}  excluded (no consent): {excluded}".format(
            total=plan.counts.get("total", 0),
            opted_in=plan.counts.get("opted_in", 0),
            excluded=plan.counts.get("excluded_from_outreach", 0),
        )
    )
    if plan.excluded_from_outreach:
        lines.append("  excluded ids: " + ", ".join(plan.excluded_from_outreach))
    lines.append("")
    lines.append("Segments")
    for name in ("active", "lapsing", "churned", "new"):
        ids = plan.segments.get(name, [])
        lines.append(f"  {name:8} {len(ids):2}  {', '.join(ids) if ids else '-'}")
    lines.append("")
    lines.append("Reactivation (ranked, opted-in lapsing and churned only)")
    if not plan.reactivation:
        lines.append("  none")
    for index, target in enumerate(plan.reactivation, start=1):
        services = ", ".join(target.service_types) or "none"
        lines.append(
            f"  {index}. {target.patient_id}  {target.segment.value:8}  "
            f"score {target.score:.3f}  {target.days_since_visit}d  "
            f"{target.visit_count} visits  {target.area}  [{services}]"
        )
        if target.reasons:
            lines.append(f"     {target.reasons[0]}")
    lines.append("")
    lines.append("Referral candidates (active, satisfied, opted in)")
    if not plan.referrals:
        lines.append("  none")
    for candidate in plan.referrals:
        lines.append(
            f"  {candidate.patient_id}  sat {candidate.satisfaction:.1f}  "
            f"last visit {candidate.days_since_visit}d ago  {candidate.area}"
        )
    lines.append("")
    lines.append("Drafts (not sent)")
    if not plan.drafts:
        lines.append("  none")
    for draft in plan.drafts:
        lines.append(
            f"  [{draft.source}/{draft.model}] {draft.patient_id}  {draft.kind.value}  "
            f"({draft.reason}, stop={draft.stop_reason})"
        )
        for paragraph in draft.body.split("\n"):
            lines.append(f"    {paragraph}")
        lines.append("")
    for note in plan.notes:
        lines.append(f"- {note}")
    return "\n".join(lines).rstrip() + "\n"


def _build_config(as_of: date) -> SegmentConfig:
    return SegmentConfig(as_of=as_of)


def run(
    patients: list[Patient],
    as_of: date,
    *,
    use_llm: bool,
    audit_path: Path,
    out_path: Path | None,
) -> GrowthPlan:
    config = _build_config(as_of)
    plan = generate_plan(
        patients,
        config,
        use_llm=use_llm,
        audit_path=audit_path,
    )
    summary = format_summary(plan)
    sys.stdout.write(summary)
    if out_path is not None:
        out_path.write_text(
            json.dumps(plan.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )
        sys.stdout.write(f"\nWrote JSON plan to {out_path}\n")
    sys.stdout.write(f"Audit log: {audit_path}\n")
    if use_llm:
        sys.stdout.write(f"LLM model: {resolve_model()}\n")
    else:
        sys.stdout.write("LLM: off (templates). Set an API key to draft with a model.\n")
    return plan


def _add_shared_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--as-of",
        dest="as_of",
        default=None,
        help="ISO date for recency math (default: today, or as_of in the file, or 2026-08-22 for demo).",
    )
    parser.add_argument(
        "--out",
        dest="out",
        default=None,
        help="Write the GrowthPlan JSON to this path.",
    )
    parser.add_argument(
        "--audit",
        dest="audit",
        default=str(DEFAULT_AUDIT_PATH),
        help="Append-only JSONL audit path.",
    )
    parser.add_argument(
        "--no-llm",
        dest="no_llm",
        action="store_true",
        help="Force templates even if an API key is present.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grow",
        description="Segment patients, rank outreach, and draft messages. Nothing is sent.",
    )
    parser.add_argument("--version", action="version", version=f"grow {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    plan_cmd = sub.add_parser("plan", help="Build a plan from a patients JSON file.")
    plan_cmd.add_argument("patients", help="Path to patients.json")
    _add_shared_flags(plan_cmd)

    demo_cmd = sub.add_parser(
        "demo",
        help="Run the bundled synthetic sample end to end with no API key.",
    )
    _add_shared_flags(demo_cmd)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        path = sample_patients_path()
        patients, file_as_of = load_intake(path)
        as_of = (
            date.fromisoformat(args.as_of)
            if args.as_of
            else (file_as_of or DEMO_AS_OF)
        )
        # Demo always uses templates so it runs with no API key.
        use_llm = False
        sys.stdout.write(f"Demo sample: {path}\n")
    else:
        path = Path(args.patients)
        patients, file_as_of = load_intake(path)
        if args.as_of:
            as_of = date.fromisoformat(args.as_of)
        elif file_as_of is not None:
            as_of = file_as_of
        else:
            as_of = date.today()
        use_llm = False if args.no_llm else has_llm_credentials()

    out_path = Path(args.out) if args.out else None
    audit_path = Path(args.audit)
    run(
        patients,
        as_of,
        use_llm=use_llm,
        audit_path=audit_path,
        out_path=out_path,
    )
    return 0
