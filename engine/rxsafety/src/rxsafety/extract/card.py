"""Build a cited DrugSafetyCard from raw sources plus FieldExtractors."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Iterable

from rxsafety.extract.field import FieldExtractor, as_text
from rxsafety.extract.judgment import extract_interactions, judge_messy_fields
from rxsafety.models import (
    Administration,
    BoxedWarning,
    Cite,
    CitedText,
    DISCLAIMER,
    DrugSafetyCard,
    HomeCareLevel,
    HomeCareSuitability,
    Interaction,
    PipelineStep,
    RawSource,
    Recall,
    Severity,
    to_jsonable,
)
from rxsafety.sources.rxnorm import resolve_name

JudgmentFn = Callable[..., dict[str, Any]]


def build_card(
    *,
    name: str,
    rxnorm: RawSource,
    label: RawSource,
    enforcement: RawSource,
    extractors: dict[str, FieldExtractor],
    judge: JudgmentFn = judge_messy_fields,
    force_offline: bool = True,
) -> DrugSafetyCard:
    steps: list[PipelineStep] = []
    rxcui, resolved_from = resolve_name(rxnorm)
    steps.append(
        PipelineStep(
            stage="normalize",
            ok=bool(rxcui),
            detail=f"RxCUI {rxcui or 'unresolved'} via {resolved_from}",
        )
    )
    steps.append(
        PipelineStep(
            stage="fetch_label",
            ok=not _empty_results(label),
            detail="openFDA drug label",
        )
    )
    steps.append(
        PipelineStep(
            stage="fetch_recalls",
            ok=not _empty_results(enforcement),
            detail=f"{len(enforcement.records())} recall records",
        )
    )

    boxed_loc = _locate(extractors, "boxed_warning", label)
    contra_loc = _locate(extractors, "contraindications", label)
    inter_loc = _locate(extractors, "drug_interactions", label)
    dose_loc = _locate(extractors, "dosage_and_administration", label)
    warn_loc = _locate(extractors, "warnings", label)
    route_loc = _locate(extractors, "route", label)

    retrieved = label.retrieved_at
    boxed_cite = _cite(label, boxed_loc.path_used or "boxed_warning")
    boxed_text = boxed_loc.text
    boxed = BoxedWarning(
        present=bool(boxed_text),
        text=boxed_text,
        cite=boxed_cite,
        confidence=boxed_loc.confidence if boxed_text else 1.0,
    )

    contraindications = _cited_chunks(
        contra_loc.text,
        cite=_cite(label, contra_loc.path_used or "contraindications"),
        confidence=contra_loc.confidence,
    )

    route_text = _join_route(route_loc.value) or _route_from_text(dose_loc.text)
    requires_infusion = _flag_infusion(route_text, dose_loc.text)
    requires_monitoring = _flag_monitoring(
        boxed_text + "\n" + dose_loc.text + "\n" + warn_loc.text
    )
    admin = Administration(
        route=route_text or "unknown",
        requires_infusion=requires_infusion,
        requires_monitoring=requires_monitoring,
        cite=_cite(label, dose_loc.path_used or route_loc.path_used or "dosage_and_administration"),
        confidence=max(route_loc.confidence, dose_loc.confidence, 0.5),
    )

    interaction_items = extract_interactions(inter_loc.text)
    inter_cite = _cite(label, inter_loc.path_used or "drug_interactions")
    interactions: list[Interaction] = []
    for item in interaction_items:
        graded = judge(
            task="interaction_severity",
            text=inter_loc.text,
            context={"with_drug": item["with_drug"]},
            force_offline=force_offline,
        )
        severity = _severity(graded.get("severity") or item.get("severity"))
        interactions.append(
            Interaction(
                with_drug=str(item["with_drug"]),
                severity=severity,
                mechanism=str(graded.get("mechanism") or item.get("mechanism") or ""),
                cite=inter_cite,
                confidence=float(graded.get("confidence") or item.get("confidence") or 0.7),
            )
        )

    judgment_blob = "\n".join(
        part
        for part in (boxed_text, dose_loc.text, warn_loc.text, inter_loc.text, contra_loc.text)
        if part
    )
    suitability_raw = judge(
        task="home_care_suitability",
        text=judgment_blob,
        context={
            "route": admin.route,
            "boxed_present": boxed.present,
            "requires_infusion": admin.requires_infusion,
            "requires_monitoring": admin.requires_monitoring,
        },
        force_offline=force_offline,
    )
    suitability = HomeCareSuitability(
        level=_level(suitability_raw.get("level")),
        reasons=[str(r) for r in (suitability_raw.get("reasons") or []) if r],
        cites=_unique_cites(
            [
                boxed.cite if boxed.present else None,
                admin.cite,
                inter_cite if interactions else None,
            ]
        ),
        confidence=float(suitability_raw.get("confidence") or 0.78),
    )

    recalls = _recalls(enforcement, extractors)
    steps.append(
        PipelineStep(
            stage="extract",
            ok=True,
            detail=(
                f"boxed={boxed.present} interactions={len(interactions)} "
                f"recalls={len(recalls)}"
            ),
        )
    )
    steps.append(
        PipelineStep(
            stage="route",
            ok=True,
            detail=f"home_care_suitability={suitability.level.value}",
        )
    )

    extractor_versions = {
        name: ext.version
        for name, ext in extractors.items()
        if ext.config.source in {"rxnorm", "openfda_label", "openfda_enforcement"}
    }
    confidence = {
        "boxed_warning": boxed.confidence,
        "contraindications": contra_loc.confidence if contraindications else 1.0,
        "interactions": (
            sum(i.confidence for i in interactions) / len(interactions) if interactions else 1.0
        ),
        "administration": admin.confidence,
        "home_care_suitability": suitability.confidence,
        "recalls": 1.0 if recalls else 1.0,
        "rxcui": 1.0 if rxcui else 0.0,
    }
    version = knowledge_version(
        name=name,
        rxcui=rxcui,
        sources=[rxnorm, label, enforcement],
        extractor_versions=extractor_versions,
    )
    display_name = _display_name(name, label, extractors)
    return DrugSafetyCard(
        rxcui=rxcui,
        name=display_name,
        resolved_from=resolved_from,
        boxed_warning=boxed,
        contraindications=contraindications,
        interactions=interactions,
        administration=admin,
        home_care_suitability=suitability,
        recalls=recalls,
        confidence=confidence,
        knowledge_version=version,
        retrieved_at=retrieved,
        live=any(src.live for src in (rxnorm, label, enforcement)),
        pipeline=steps,
        notices=[DISCLAIMER],
        extractor_versions=extractor_versions,
    )


def knowledge_version(
    *,
    name: str,
    rxcui: str,
    sources: Iterable[RawSource],
    extractor_versions: dict[str, int],
) -> str:
    payload = {
        "name": name.strip().lower(),
        "rxcui": rxcui,
        "sources": [
            {
                "source": s.source,
                "url": s.url,
                "live": s.live,
                "payload_sha256": _sha(json.dumps(s.payload, sort_keys=True, default=str)),
            }
            for s in sources
        ],
        "extractors": extractor_versions,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return _sha(blob)[:16]


def _locate(extractors: dict[str, FieldExtractor], field: str, raw: RawSource):
    ext = extractors.get(field)
    if ext is None:
        from rxsafety.extract.field import LocateResult

        return LocateResult(value=None, path_used=None, confidence=0.0, empty=True, text="")
    return ext.locate(raw)


def _cite(raw: RawSource, section: str) -> Cite:
    return Cite(
        source=raw.source,
        url=raw.url,
        section=section,
        retrieved_at=raw.retrieved_at,
    )


def _cited_chunks(text: str, *, cite: Cite, confidence: float) -> list[CitedText]:
    if not text.strip():
        return []
    chunks = _split_points(text)
    return [CitedText(text=chunk, cite=cite, confidence=confidence) for chunk in chunks[:8]]


def _split_points(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.•;])\s+", cleaned)
    kept = [p.strip() for p in parts if len(p.strip()) > 24]
    return kept[:8] or [cleaned[:600]]


def _join_route(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(v).strip() for v in value if str(v).strip())
    return as_text(value)


def _route_from_text(text: str) -> str:
    blob = text.lower()
    if "intravenous" in blob or re.search(r"\biv\b", blob):
        return "INTRAVENOUS"
    if "subcutaneous" in blob:
        return "SUBCUTANEOUS"
    if "intramuscular" in blob:
        return "INTRAMUSCULAR"
    if "oral" in blob or "tablet" in blob:
        return "ORAL"
    return ""


def _flag_infusion(route: str, dose_text: str) -> bool:
    blob = f"{route}\n{dose_text}".lower()
    return "infusion" in blob or "intravenous" in blob or bool(re.search(r"\biv\b", blob))


def _flag_monitoring(text: str) -> bool:
    blob = text.lower()
    markers = ("inr", "monitor", "trough", "blood glucose", "therapeutic drug")
    return any(m in blob for m in markers)


def _recalls(raw: RawSource, extractors: dict[str, FieldExtractor]) -> list[Recall]:
    out: list[Recall] = []
    class_ext = extractors.get("classification")
    status_ext = extractors.get("status")
    reason_ext = extractors.get("reason_for_recall")
    for record in raw.records():
        wrapped = {"results": [record]}
        classification = class_ext.locate(wrapped).text if class_ext else as_text(record.get("classification"))
        status = status_ext.locate(wrapped).text if status_ext else as_text(record.get("status"))
        reason = reason_ext.locate(wrapped).text if reason_ext else as_text(record.get("reason_for_recall"))
        if not (classification or status or reason):
            continue
        out.append(
            Recall(
                classification=classification or "unknown",
                status=status or "unknown",
                reason=reason or "unspecified",
                cite=_cite(raw, "enforcement"),
                confidence=1.0 if classification else 0.4,
            )
        )
    return out


def _display_name(name: str, label: RawSource, extractors: dict[str, FieldExtractor]) -> str:
    generic = _locate(extractors, "generic_name", label).text
    if generic:
        first = generic.split("\n", 1)[0].strip()
        if first:
            return first.title() if first.isupper() else first
    return name.strip()


def _empty_results(raw: RawSource) -> bool:
    payload = raw.payload
    if isinstance(payload, dict) and payload.get("error"):
        return True
    return not raw.records()


def _unique_cites(cites: list[Cite | None]) -> list[Cite]:
    seen: set[tuple[str, str, str]] = set()
    out: list[Cite] = []
    for cite in cites:
        if cite is None:
            continue
        key = (cite.source, cite.section, cite.url)
        if key in seen:
            continue
        seen.add(key)
        out.append(cite)
    return out


def _severity(value: Any) -> Severity:
    token = str(value or "").lower()
    for sev in Severity:
        if sev.value == token:
            return sev
    return Severity.MAJOR


def _level(value: Any) -> HomeCareLevel:
    token = str(value or "").lower()
    for level in HomeCareLevel:
        if level.value == token:
            return level
    return HomeCareLevel.CLINICIAN_ONLY


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def card_to_dict(card: DrugSafetyCard) -> dict[str, Any]:
    return to_jsonable(card)
