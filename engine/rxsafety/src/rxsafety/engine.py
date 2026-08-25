"""Public facade: fetch, extract, store, health, heal, and prescription triage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from rxsafety.audit import append_event, recent_events
from rxsafety.extract.card import build_card
from rxsafety.extract.configs import default_extractors
from rxsafety.extract.field import FieldExtractor
from rxsafety.extract.judgment import judge_messy_fields
from rxsafety.heal.demo import run_heal_demo, run_heal_escalate_demo
from rxsafety.heal.golden import canary_golden, load_golden, load_all_goldens
from rxsafety.heal.health import health_check
from rxsafety.heal.repair import repair as repair_extractor
from rxsafety.httputil import live_enabled
from rxsafety.models import (
    DISCLAIMER,
    DrugSafetyCard,
    HomeCareLevel,
    HOME_CARE_RANK,
    SafetyTriageReport,
    Severity,
    TriageFinding,
)
from rxsafety.sources.openfda_enforcement import OpenFdaEnforcementAdapter
from rxsafety.sources.openfda_label import OpenFdaLabelAdapter
from rxsafety.sources.rxnorm import RxNormAdapter
from rxsafety.store import KnowledgeStore

SAMPLE_DRUGS = (
    "warfarin",
    "ibuprofen",
    "insulin",
    "amoxicillin",
    "methotrexate",
    "vancomycin",
)

LEVEL_TO_ACTION = {
    HomeCareLevel.HOME_OK: "clear_for_home",
    HomeCareLevel.NURSE_SUPERVISED: "nurse_supervised",
    HomeCareLevel.CLINICIAN_ONLY: "escalate_clinician",
    HomeCareLevel.NOT_HOME: "not_home",
}


class SafetyEngine:
    def __init__(
        self,
        *,
        live: bool | None = None,
        data_dir: str | Path | None = None,
        store: KnowledgeStore | None = None,
        audit_log: str | Path | None = None,
        judge: Callable[..., dict[str, Any]] = judge_messy_fields,
        force_offline_judge: bool = True,
    ) -> None:
        self.live = live_enabled(live)
        self.store = store or KnowledgeStore(data_dir)
        self.audit_log = audit_log
        self.judge = judge
        self.force_offline_judge = force_offline_judge
        self.rxnorm = RxNormAdapter()
        self.label = OpenFdaLabelAdapter()
        self.enforcement = OpenFdaEnforcementAdapter()

    @classmethod
    def replay(cls, **kwargs: Any) -> SafetyEngine:
        kwargs.setdefault("live", False)
        return cls(**kwargs)

    def extractors(self) -> dict[str, FieldExtractor]:
        return self.store.extractors()

    def card(self, name: str) -> DrugSafetyCard:
        drug = name.strip()
        if not drug:
            raise ValueError("drug name is required")
        rxnorm = self.rxnorm.fetch(drug, live=self.live)
        append_event(
            "fetch",
            path=self.audit_log,
            source=rxnorm.source,
            identifier=drug,
            url=rxnorm.url,
            live=rxnorm.live,
            cite={"source": rxnorm.source, "url": rxnorm.url, "section": "rxcui", "retrieved_at": rxnorm.retrieved_at},
        )
        label = self.label.fetch(drug, live=self.live)
        append_event(
            "fetch",
            path=self.audit_log,
            source=label.source,
            identifier=drug,
            url=label.url,
            live=label.live,
            cite={"source": label.source, "url": label.url, "section": "label", "retrieved_at": label.retrieved_at},
        )
        enforcement = self.enforcement.fetch(drug, live=self.live)
        append_event(
            "fetch",
            path=self.audit_log,
            source=enforcement.source,
            identifier=drug,
            url=enforcement.url,
            live=enforcement.live,
            cite={
                "source": enforcement.source,
                "url": enforcement.url,
                "section": "enforcement",
                "retrieved_at": enforcement.retrieved_at,
            },
        )
        card = build_card(
            name=drug,
            rxnorm=rxnorm,
            label=label,
            enforcement=enforcement,
            extractors=self.extractors(),
            judge=self.judge,
            force_offline=self.force_offline_judge or not self.live,
        )
        self.store.put_card(card)
        append_event(
            "extract",
            path=self.audit_log,
            identifier=drug,
            rxcui=card.rxcui,
            knowledge_version=card.knowledge_version,
            home_care_level=card.home_care_suitability.level.value,
            boxed_warning=card.boxed_warning.present,
            live=card.live,
            cites=[c.to_dict() for c in card.home_care_suitability.cites],
        )
        return card

    def triage(
        self,
        *,
        drug: str | None = None,
        drugs: list[str] | None = None,
        patient_meds: list[str] | None = None,
        prescription: str | None = None,
    ) -> SafetyTriageReport:
        names = _collect_names(drug=drug, drugs=drugs, prescription=prescription)
        if not names:
            raise ValueError("Provide a drug name, a drugs list, or prescription text.")
        others = [m.strip() for m in (patient_meds or []) if m and m.strip()]
        findings: list[TriageFinding] = []
        for name in names:
            card = self.card(name)
            interactions = [
                item
                for item in card.interactions
                if _interaction_hits(item.with_drug, others + [n for n in names if n.lower() != name.lower()])
            ]
            level = card.home_care_suitability.level
            reasons = list(card.home_care_suitability.reasons)
            if any(item.severity == Severity.MAJOR for item in interactions):
                if HOME_CARE_RANK[level] < HOME_CARE_RANK[HomeCareLevel.CLINICIAN_ONLY]:
                    level = HomeCareLevel.CLINICIAN_ONLY
                partners = ", ".join(sorted({item.with_drug for item in interactions if item.severity == Severity.MAJOR}))
                reasons.append(f"Major interaction with current meds: {partners}.")
            action = LEVEL_TO_ACTION[level]
            findings.append(
                TriageFinding(
                    drug=card.name,
                    home_care_level=level,
                    action=action,
                    reasons=reasons,
                    interactions=interactions or [i for i in card.interactions[:3]],
                    card_version=card.knowledge_version,
                    cites=card.home_care_suitability.cites,
                )
            )
        overall = _overall_action([f.action for f in findings])
        summary = _triage_summary(findings, overall)
        return SafetyTriageReport(
            findings=findings,
            overall_action=overall,
            summary=summary,
            notices=[DISCLAIMER],
            live=self.live,
        )

    def health(self, *, identifier: str = "warfarin") -> dict[str, Any]:
        extractors = self.extractors()
        reports = []
        for source, adapter in (
            ("rxnorm", self.rxnorm),
            ("openfda_label", self.label),
            ("openfda_enforcement", self.enforcement),
        ):
            raw = adapter.fetch(identifier, live=False)
            golden = load_golden(source, identifier)
            report = health_check(
                source,
                [ext for ext in extractors.values() if ext.config.source == source],
                raw,
                golden=golden,
                identifier=identifier,
            )
            reports.append(report.to_dict())
        last_fetch = recent_events("fetch", limit=6, path=self.audit_log)
        recalls = []
        for drug in SAMPLE_DRUGS:
            raw = self.enforcement.fetch(drug, live=False)
            for record in raw.records()[:1]:
                recalls.append(
                    {
                        "drug": drug,
                        "classification": record.get("classification"),
                        "status": record.get("status"),
                        "reason": record.get("reason_for_recall"),
                        "cite": {
                            "source": raw.source,
                            "url": raw.url,
                            "section": "enforcement",
                            "retrieved_at": raw.retrieved_at,
                        },
                    }
                )
        return {
            "disclaimer": DISCLAIMER,
            "live": self.live,
            "canary": identifier,
            "extractor_versions": self.store.extractor_versions(),
            "sources": reports,
            "last_retrievals": last_fetch,
            "recent_recalls": recalls,
            "recent_heals": self.store.recent_heals(limit=10),
            "goldens": [g.to_dict() for g in load_all_goldens()],
        }

    def heal_demo(self) -> dict[str, Any]:
        result = run_heal_demo(extractors=default_extractors())
        if result.get("healed") and result.get("repair"):
            from rxsafety.models import RepairRecord, RepairEvidence, RepairStatus

            raw = result["repair"]
            record = RepairRecord(
                broken_field=raw["broken_field"],
                source=raw["source"],
                status=RepairStatus(raw["status"]),
                old_config=raw["old_config"],
                new_config=raw.get("new_config"),
                evidence=RepairEvidence(
                    method=raw["evidence"]["method"],
                    candidates=raw["evidence"]["candidates"],
                    chosen=raw["evidence"].get("chosen"),
                    last_known_good_preview=raw["evidence"].get("last_known_good_preview") or "",
                    notes=raw["evidence"].get("notes") or "",
                ),
                timestamp=raw["timestamp"],
                version=raw["version"],
                reason=raw["reason"],
            )
            self.store.apply_repair(record)
            append_event(
                "heal",
                path=self.audit_log,
                field=record.broken_field,
                status=record.status.value,
                old_locator=record.old_config.get("locator"),
                new_locator=(record.new_config or {}).get("locator"),
                version=record.version,
                evidence=record.evidence.to_dict(),
            )
        elif result.get("escalated") and result.get("repair"):
            append_event(
                "heal",
                path=self.audit_log,
                status="escalated",
                detail=result["repair"],
            )
        return result

    def heal_field(self, source: str, field: str, identifier: str = "warfarin") -> dict[str, Any]:
        adapter = {"rxnorm": self.rxnorm, "openfda_label": self.label, "openfda_enforcement": self.enforcement}[source]
        raw = adapter.fetch(identifier, live=False)
        extractors = self.extractors()
        ext = extractors[field]
        golden = load_golden(source, identifier) or canary_golden()
        record = repair_extractor(
            source,
            field,
            raw,
            extractor=ext,
            golden=golden,
            all_extractors=[e for e in extractors.values() if e.config.source == source],
        )
        if record.status.value == "healed":
            self.store.apply_repair(record)
        else:
            self.store.record_heal(record)
        append_event("heal", path=self.audit_log, **record.to_dict())
        return record.to_dict()


def _collect_names(*, drug: str | None, drugs: list[str] | None, prescription: str | None) -> list[str]:
    names: list[str] = []
    if drug and drug.strip():
        names.append(drug.strip())
    if drugs:
        names.extend(item.strip() for item in drugs if item and item.strip())
    if prescription and prescription.strip():
        names.extend(_names_from_text(prescription))
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(name)
    return out


def _names_from_text(text: str) -> list[str]:
    known = list(SAMPLE_DRUGS)
    blob = text.lower()
    found = [name for name in known if name in blob]
    return found or [line.strip(" -*") for line in text.splitlines() if line.strip()][:6]


def _interaction_hits(partner: str, others: list[str]) -> bool:
    blob = partner.lower()
    for other in others:
        token = other.strip().lower()
        if token and token in blob:
            return True
        if token.endswith("s") and token[:-1] in blob:
            return True
        if "nsaid" in blob and token in {"ibuprofen", "naproxen", "aspirin"}:
            return True
        if "antibiotic" in blob and token in {"amoxicillin", "ciprofloxacin", "vancomycin"}:
            return True
    return False


def _overall_action(actions: list[str]) -> str:
    rank = ["not_home", "escalate_clinician", "nurse_supervised", "clear_for_home"]
    for item in rank:
        if item in actions:
            return item
    return "escalate_clinician"


def _triage_summary(findings: list[TriageFinding], overall: str) -> str:
    if not findings:
        return "No drugs to triage. A clinician must review the original prescription."
    lines = [
        "rxsafety home-care routing (information tooling, not a medical device)",
        f"Overall: {overall}",
        "",
    ]
    for finding in findings:
        lines.append(f"- {finding.drug}: {finding.action} ({finding.home_care_level.value})")
        for reason in finding.reasons[:3]:
            lines.append(f"    {reason}")
    lines.append("")
    lines.append(DISCLAIMER)
    return "\n".join(lines)
