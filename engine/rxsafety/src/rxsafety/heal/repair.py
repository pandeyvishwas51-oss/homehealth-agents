"""Repair a broken FieldExtractor by re-deriving its locator from the raw source."""

from __future__ import annotations

import re
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any, Callable

from rxsafety.extract.field import FieldExtractor, as_text, is_empty, walk_path
from rxsafety.heal.health import health_check
from rxsafety.models import (
    FieldExtractorConfig,
    FieldStatus,
    Golden,
    RepairEvidence,
    RepairRecord,
    RepairStatus,
    isoformat,
    utcnow,
)

SCORE_THRESHOLD = 0.72
JudgmentFn = Callable[..., dict[str, Any]]


def repair(
    source: str,
    broken_field: str,
    raw: Any,
    *,
    extractor: FieldExtractor,
    golden: Golden | None = None,
    all_extractors: list[FieldExtractor] | None = None,
    judge: JudgmentFn | None = None,
) -> RepairRecord:
    """Propose a new locator, validate against golden, hot-swap only if it passes."""

    old = extractor.config
    last_known = (
        (golden.fields.get(broken_field).content_preview if golden and broken_field in golden.fields else "")
        or old.known_good_preview
        or ""
    )
    document = _document(raw, old.document_root)
    candidates = rank_candidates(
        document,
        last_known=last_known,
        signature=old.semantic_signature,
        skip={old.locator, *old.aliases},
    )
    chosen = None
    method = "content_match"
    if candidates and candidates[0]["score"] >= SCORE_THRESHOLD:
        chosen = candidates[0]["key"]
    elif judge is not None:
        method = "model"
        suggestion = _ask_model(judge, broken_field, document, last_known, old.semantic_signature)
        if suggestion and _key_exists(document, suggestion):
            chosen = suggestion
            # Boost the chosen candidate into the evidence list.
            candidates.insert(
                0,
                {"key": suggestion, "score": 0.9, "preview": as_text(walk_path(document, suggestion))[:160]},
            )

    evidence = RepairEvidence(
        method=method,
        candidates=candidates[:8],
        chosen=chosen,
        last_known_good_preview=last_known[:240],
        notes="" if chosen else "No locator scored above the accept threshold.",
    )
    timestamp = isoformat(utcnow())
    if not chosen:
        return RepairRecord(
            broken_field=broken_field,
            source=source,
            status=RepairStatus.ESCALATED,
            old_config=old.to_dict(),
            new_config=None,
            evidence=evidence,
            timestamp=timestamp,
            version=old.version,
            reason="Repair could not find a matching key; flagged for a human.",
        )

    new_cfg = replace(
        old,
        locator=chosen,
        aliases=_aliases_with(old, chosen),
        version=old.version + 1,
        known_good_preview=(last_known or as_text(_read_key(document, chosen)))[:240],
    )
    proposed = FieldExtractor(new_cfg)
    if not _validate_proposal(source, proposed, raw, golden, all_extractors, broken_field):
        evidence.notes = "Proposed locator failed golden validation."
        return RepairRecord(
            broken_field=broken_field,
            source=source,
            status=RepairStatus.ESCALATED,
            old_config=old.to_dict(),
            new_config=new_cfg.to_dict(),
            evidence=evidence,
            timestamp=timestamp,
            version=old.version,
            reason="Repair found a candidate but it failed golden validation; not swapped.",
        )

    return RepairRecord(
        broken_field=broken_field,
        source=source,
        status=RepairStatus.HEALED,
        old_config=old.to_dict(),
        new_config=new_cfg.to_dict(),
        evidence=evidence,
        timestamp=timestamp,
        version=new_cfg.version,
        reason=f"Locator moved {old.locator!r} -> {chosen!r} and passed golden checks.",
    )


def rank_candidates(
    document: Any,
    *,
    last_known: str,
    signature: list[str],
    skip: set[str],
) -> list[dict[str, Any]]:
    known = _normalize(last_known)
    scored: list[dict[str, Any]] = []
    for key, value in iter_fields(document):
        if key in skip:
            continue
        text = as_text(value)
        if not text:
            continue
        score = 0.0
        norm = _normalize(text)
        if known and known == norm:
            score = 1.0
        elif known:
            # Prefer matching the preview against the start of the field.
            window = norm[: max(len(known) + 80, 400)]
            score = SequenceMatcher(None, known, window).ratio()
            if known in norm:
                score = max(score, 0.92)
        sig_hits = 0
        blob = text.lower()
        key_blob = key.lower().replace("_", " ").replace(".", " ")
        for token in signature:
            t = token.lower()
            if t in blob:
                sig_hits += 1
            if t in key_blob:
                score += 0.08
        if signature:
            score += 0.12 * (sig_hits / max(1, len(signature)))
        score = min(score, 1.0)
        dotted = key.count(".")
        numeric = sum(part.isdigit() for part in key.split("."))
        scored.append(
            {
                "key": key,
                "score": round(score, 4),
                "preview": text[:160],
                "depth": dotted,
                "numeric": numeric,
            }
        )
    scored.sort(key=lambda item: (-item["score"], item["numeric"], item["depth"], len(item["key"])))
    return scored


def iter_fields(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:
    found: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if not is_empty(value):
                found.append((path if prefix else str(key), value))
            found.extend(iter_fields(value, path))
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            path = f"{prefix}.{idx}" if prefix else str(idx)
            found.extend(iter_fields(value, path))
    return found


def apply_repair(extractors: dict[str, FieldExtractor], record: RepairRecord) -> dict[str, FieldExtractor]:
    """Hot-swap the healed extractor in the live table. No-op on escalate."""
    if record.status != RepairStatus.HEALED or not record.new_config:
        return extractors
    updated = dict(extractors)
    updated[record.broken_field] = FieldExtractor(FieldExtractorConfig.from_dict(record.new_config))
    return updated


def _validate_proposal(
    source: str,
    proposed: FieldExtractor,
    raw: Any,
    golden: Golden | None,
    all_extractors: list[FieldExtractor] | None,
    broken_field: str,
) -> bool:
    located = proposed.locate(raw)
    if located.empty:
        return False
    required = False
    if golden is not None and broken_field in golden.fields:
        required = golden.fields[broken_field].must_exist
    contract = proposed.check_contract(located, required_override=required or True)
    if not contract.ok:
        return False
    peers = list(all_extractors or [])
    replaced = False
    mixed: list[FieldExtractor] = []
    for ext in peers:
        if ext.field_name == broken_field:
            mixed.append(proposed)
            replaced = True
        else:
            mixed.append(ext)
    if not replaced:
        mixed.append(proposed)
    report = health_check(source, mixed, raw, golden=golden)
    field = next((f for f in report.fields if f.field_name == broken_field), None)
    return field is not None and field.status == FieldStatus.OK


def _document(raw: Any, document_root: str) -> Any:
    from rxsafety.extract.field import resolve_document

    return resolve_document(raw, document_root)


def _aliases_with(old: Any, chosen: str) -> list[str]:
    aliases = [old.locator, *[a for a in old.aliases if a != chosen]]
    out: list[str] = []
    for item in aliases:
        if item and item != chosen and item not in out:
            out.append(item)
    return out


def _read_key(document: Any, key: str) -> Any:
    if isinstance(document, dict) and key in document:
        return document[key]
    return walk_path(document, key)


def _key_exists(document: Any, key: str) -> bool:
    return not is_empty(_read_key(document, key))


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _ask_model(
    judge: JudgmentFn,
    field: str,
    document: Any,
    last_known: str,
    signature: list[str],
) -> str | None:
    keys = sorted({key for key, _ in iter_fields(document)})[:80]
    try:
        result = judge(
            task="locator_repair",
            text=f"field={field}\npreview={last_known[:400]}\nkeys={keys}",
            context={"field": field, "signature": signature, "keys": keys},
            force_offline=True,
        )
    except Exception:
        return None
    if not isinstance(result, dict):
        return None
    suggestion = result.get("locator") or result.get("key")
    if isinstance(suggestion, str) and suggestion.strip():
        return suggestion.strip()
    return None
