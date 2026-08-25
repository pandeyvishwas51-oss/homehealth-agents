from __future__ import annotations

from copy import deepcopy

from rxsafety.extract.configs import default_extractors
from rxsafety.extract.field import FieldExtractor
from rxsafety.heal.demo import load_healthy_raw, load_variant_raw, run_heal_demo, run_heal_escalate_demo
from rxsafety.heal.golden import canary_golden
from rxsafety.heal.health import health_check
from rxsafety.heal.repair import apply_repair, repair
from rxsafety.models import FieldStatus, RawSource, RepairStatus


CANARY = "openfda_label"


def test_canary_is_healthy_on_shipped_extractors() -> None:
    extractors = [ext for ext in default_extractors().values() if ext.config.source == CANARY]
    report = health_check(CANARY, extractors, load_healthy_raw(), golden=canary_golden(), identifier="warfarin")
    assert report.healthy
    names = {f.field_name: f.status for f in report.fields}
    assert names["boxed_warning"] == FieldStatus.OK
    assert names["drug_interactions"] == FieldStatus.OK


def test_variant_breaks_drug_interactions() -> None:
    extractors = [ext for ext in default_extractors().values() if ext.config.source == CANARY]
    report = health_check(CANARY, extractors, load_variant_raw(), golden=canary_golden(), identifier="warfarin")
    assert report.healthy is False
    broken = [f for f in report.fields if f.status == FieldStatus.BROKEN]
    assert any(f.field_name == "drug_interactions" for f in broken)


def test_detect_repair_validate_swap_cycle() -> None:
    result = run_heal_demo()
    assert result["healed"] is True
    assert result["escalated"] is False
    stages = [step["stage"] for step in result["steps"]]
    assert stages[:4] == ["healthy_canary", "detect_break", "repair", "validate_and_swap"]
    assert result["old_config"]["locator"] == "drug_interactions"
    assert result["new_config"]["locator"] == "interactions_with_other_medicines"
    assert "drug_interactions" in result["new_config"]["aliases"]
    assert result["new_config"]["version"] == result["old_config"]["version"] + 1
    from rxsafety.models import FieldExtractorConfig

    healed = FieldExtractor(FieldExtractorConfig.from_dict(result["new_config"]))
    located = healed.locate(load_variant_raw())
    assert located.empty is False
    assert "concomitant" in located.text.lower()
    # Original fixture still works via alias.
    original = healed.locate(load_healthy_raw())
    assert original.empty is False


def test_repair_fails_validation_escalates() -> None:
    result = run_heal_escalate_demo()
    assert result["escalated"] is True
    assert result["healed"] is False
    assert result["repair"]["status"] == RepairStatus.ESCALATED.value
    assert result["repair"]["new_config"] is None or result["repair"]["status"] == "escalated"
    # Extractor table must not have been swapped; shipped locator stays.
    shipped = default_extractors()["drug_interactions"]
    assert shipped.config.locator == "drug_interactions"
    assert shipped.version == 1


def test_apply_repair_hot_swaps_only_when_healed() -> None:
    table = default_extractors()
    record = repair(
        CANARY,
        "drug_interactions",
        load_variant_raw(),
        extractor=table["drug_interactions"],
        golden=canary_golden(),
        all_extractors=[ext for ext in table.values() if ext.config.source == CANARY],
    )
    assert record.status == RepairStatus.HEALED
    updated = apply_repair(table, record)
    assert updated["drug_interactions"].config.locator == "interactions_with_other_medicines"
    assert updated["drug_interactions"].version == 2

    payload = deepcopy(load_healthy_raw().payload)
    payload["results"][0].pop("drug_interactions", None)
    missing = RawSource(
        source=CANARY,
        identifier="warfarin",
        url="https://api.fda.gov/drug/label.json",
        retrieved_at="2026-01-01T00:00:00+00:00",
        payload=payload,
        live=False,
    )
    escalated = repair(
        CANARY,
        "drug_interactions",
        missing,
        extractor=default_extractors()["drug_interactions"],
        golden=canary_golden(),
        all_extractors=[ext for ext in default_extractors().values() if ext.config.source == CANARY],
    )
    assert escalated.status == RepairStatus.ESCALATED
    unchanged = apply_repair(default_extractors(), escalated)
    assert unchanged["drug_interactions"].config.locator == "drug_interactions"
