"""Intake -> extract -> catalog match -> triage -> audit -> report."""

from __future__ import annotations

from pathlib import Path

from rxtriage.audit import append_audit, utcnow
from rxtriage.catalog import ServiceCatalog
from rxtriage.extract import extract_prescription
from rxtriage.models import Action, TriageDecision, TriageReport
from rxtriage.triage import decide

SAFETY_NOTICE = (
    "Decision-support only. A licensed clinician must make every clinical call. "
    "This prototype is not for clinical use without validation."
)


def run_triage(
    source: str,
    *,
    catalog: ServiceCatalog | None = None,
    catalog_path: str | Path | None = None,
    audit_log: str | Path | None = None,
    doctor_signoff_present: bool = False,
    source_kind_hint: str | None = None,
    force_offline: bool = False,
    write_audit: bool = True,
) -> TriageReport:
    loaded = catalog or ServiceCatalog.load(catalog_path)
    extracted = extract_prescription(
        source,
        known_names=loaded.medication_names(),
        source_kind_hint=source_kind_hint,
        force_offline=force_offline,
    )
    decisions: list[TriageDecision] = []
    for item in extracted.items:
        match = loaded.match(item)
        decisions.append(
            decide(
                item,
                match,
                low_confidence_threshold=loaded.low_confidence_threshold,
                doctor_signoff_present=doctor_signoff_present,
            )
        )
    report = TriageReport(
        input_hash=extracted.input_hash,
        model_used=extracted.model_used,
        timestamp=utcnow(),
        source_kind=extracted.source_kind,
        decisions=decisions,
        summary=build_summary(decisions),
        notices=[SAFETY_NOTICE],
        degraded=extracted.degraded,
        refusal=extracted.refusal,
    )
    if write_audit:
        append_audit(report, path=audit_log)
    return report


def build_summary(decisions: list[TriageDecision]) -> str:
    if not decisions:
        return (
            "No items extracted. A doctor must review the original prescription.\n"
            f"{SAFETY_NOTICE}"
        )

    groups = {
        Action.DELIVER_NOW: [],
        Action.NEEDS_DOCTOR_REVIEW: [],
        Action.NOT_DELIVERABLE: [],
    }
    for decision in decisions:
        groups[decision.action].append(decision)

    lines = [
        "Triage summary (decision-support only; a doctor makes every clinical call)",
        "",
        _section("Deliver now", groups[Action.DELIVER_NOW]),
        "",
        _section("Needs doctor review", groups[Action.NEEDS_DOCTOR_REVIEW]),
        "",
        _section("Not deliverable", groups[Action.NOT_DELIVERABLE]),
    ]
    return "\n".join(lines)


def _section(title: str, decisions: list[TriageDecision]) -> str:
    header = f"{title} ({len(decisions)}):"
    if not decisions:
        return header + "\n- none"
    rows = []
    for decision in decisions:
        item = decision.item
        service = decision.match.service_name or "unmatched service"
        dose = f" {item.strength}" if item.strength else ""
        route = item.route.value
        rows.append(
            f"- {item.medication_name}{dose} ({route}) -> {service}. {decision.reason} "
            f"[confidence {item.confidence:.2f}]"
        )
    return header + "\n" + "\n".join(rows)
