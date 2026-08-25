"""Deterministic self-heal demo: inject a renamed openFDA key, detect, repair, swap."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from rxsafety.extract.configs import default_extractors
from rxsafety.extract.field import FieldExtractor
from rxsafety.heal.golden import canary_golden
from rxsafety.heal.health import health_check
from rxsafety.heal.repair import apply_repair, repair
from rxsafety.models import FieldStatus, RawSource, RepairStatus, isoformat, utcnow
from rxsafety.paths import variant_path
from rxsafety.sources.base import load_json_path
from rxsafety.sources.openfda_label import OpenFdaLabelAdapter


VARIANT_NAME = "openfda_label_variant.json"
CANARY_DRUG = "warfarin"
CANARY_SOURCE = "openfda_label"
CANARY_FIELD = "drug_interactions"


def load_variant_raw() -> RawSource:
    path = variant_path(VARIANT_NAME)
    payload = load_json_path(path)
    adapter = OpenFdaLabelAdapter()
    return RawSource(
        source=CANARY_SOURCE,
        identifier=CANARY_DRUG,
        url=adapter.url_for(CANARY_DRUG),
        retrieved_at=isoformat(utcnow()),
        payload=payload,
        live=False,
        fixture_path=str(path),
    )


def load_healthy_raw() -> RawSource:
    return OpenFdaLabelAdapter().fetch(CANARY_DRUG, live=False)


def run_heal_demo(
    *,
    extractors: dict[str, FieldExtractor] | None = None,
    variant: RawSource | None = None,
) -> dict[str, Any]:
    """
    healthy canary -> inject renamed-key variant -> BROKEN -> repair -> validate -> swap.

    Fully offline. No API key.
    """

    table = dict(extractors or default_extractors())
    golden = canary_golden()
    healthy_raw = load_healthy_raw()
    variant_raw = variant or load_variant_raw()
    source_extractors = [ext for ext in table.values() if ext.config.source == CANARY_SOURCE]

    steps: list[dict[str, Any]] = []
    healthy = health_check(CANARY_SOURCE, source_extractors, healthy_raw, golden=golden, identifier=CANARY_DRUG)
    steps.append(_step("healthy_canary", healthy.healthy, healthy.to_dict()))
    if not healthy.healthy:
        raise RuntimeError("Shipped extractors fail the warfarin canary; demo cannot start.")

    broken = health_check(CANARY_SOURCE, source_extractors, variant_raw, golden=golden, identifier=CANARY_DRUG)
    broken_fields = [f for f in broken.fields if f.status == FieldStatus.BROKEN]
    steps.append(
        _step(
            "detect_break",
            not broken.healthy,
            {
                "healthy": broken.healthy,
                "broken_fields": [f.to_dict() for f in broken_fields],
            },
        )
    )
    if not broken_fields:
        return {
            "healed": False,
            "escalated": False,
            "steps": steps,
            "reason": "Variant did not break any field; nothing to repair.",
        }

    target = next((f for f in broken_fields if f.field_name == CANARY_FIELD), broken_fields[0])
    extractor = table[target.field_name]
    record = repair(
        CANARY_SOURCE,
        target.field_name,
        variant_raw,
        extractor=extractor,
        golden=golden,
        all_extractors=source_extractors,
    )
    steps.append(
        _step(
            "repair",
            record.status == RepairStatus.HEALED,
            record.to_dict(),
        )
    )
    if record.status != RepairStatus.HEALED:
        steps.append(_step("escalate", True, {"reason": record.reason}))
        return {
            "healed": False,
            "escalated": True,
            "steps": steps,
            "repair": record.to_dict(),
            "old_config": record.old_config,
            "new_config": record.new_config,
        }

    table = apply_repair(table, record)
    healed_extractors = [ext for ext in table.values() if ext.config.source == CANARY_SOURCE]
    healed = health_check(CANARY_SOURCE, healed_extractors, variant_raw, golden=golden, identifier=CANARY_DRUG)
    still_broken = [f.field_name for f in healed.fields if f.status == FieldStatus.BROKEN]
    steps.append(
        _step(
            "validate_and_swap",
            healed.healthy,
            {"healthy": healed.healthy, "still_broken": still_broken, "versions": {k: v.version for k, v in table.items()}},
        )
    )
    # Original canary should still work because the old locator is kept as an alias.
    still_healthy = health_check(CANARY_SOURCE, healed_extractors, healthy_raw, golden=golden, identifier=CANARY_DRUG)
    steps.append(_step("original_still_ok", still_healthy.healthy, still_healthy.to_dict()))

    return {
        "healed": healed.healthy,
        "escalated": False,
        "steps": steps,
        "repair": record.to_dict(),
        "old_config": record.old_config,
        "new_config": record.new_config,
        "extractors": {name: ext.config.to_dict() for name, ext in table.items()},
    }


def run_heal_escalate_demo() -> dict[str, Any]:
    """Variant with the field deleted entirely: repair must escalate, not swap."""
    table = default_extractors()
    golden = canary_golden()
    healthy_raw = load_healthy_raw()
    payload = deepcopy(healthy_raw.payload)
    doc = payload["results"][0]
    doc.pop("drug_interactions", None)
    variant = RawSource(
        source=CANARY_SOURCE,
        identifier=CANARY_DRUG,
        url=healthy_raw.url,
        retrieved_at=healthy_raw.retrieved_at,
        payload=payload,
        live=False,
        fixture_path=None,
    )
    source_extractors = [ext for ext in table.values() if ext.config.source == CANARY_SOURCE]
    broken = health_check(CANARY_SOURCE, source_extractors, variant, golden=golden, identifier=CANARY_DRUG)
    target = next(f for f in broken.fields if f.field_name == CANARY_FIELD)
    record = repair(
        CANARY_SOURCE,
        target.field_name,
        variant,
        extractor=table[CANARY_FIELD],
        golden=golden,
        all_extractors=source_extractors,
    )
    return {
        "healed": record.status == RepairStatus.HEALED,
        "escalated": record.status == RepairStatus.ESCALATED,
        "repair": record.to_dict(),
        "detect": broken.to_dict(),
    }


def _step(name: str, ok: bool, detail: Any) -> dict[str, Any]:
    return {"stage": name, "ok": bool(ok), "detail": detail, "at": isoformat(utcnow())}
