from __future__ import annotations

import json
from pathlib import Path

import pytest

from rxtriage.catalog import CatalogError, ServiceCatalog
from rxtriage.models import ImpliedService, RiskClass, Route, RxItem
from tests.helpers import make_item


def test_load_default_catalog() -> None:
    catalog = ServiceCatalog.load()
    assert catalog.data.version == "1.0"
    assert catalog.low_confidence_threshold == 0.7
    assert catalog.get_service("iv_infusion") is not None
    assert catalog.get_service("missing") is None
    names = [n.lower() for n in catalog.medication_names()]
    assert "ceftriaxone" in names
    assert "rocephin" in names


def test_load_custom_path(tmp_catalog: Path) -> None:
    catalog = ServiceCatalog.load(tmp_catalog)
    assert catalog.path == tmp_catalog
    assert catalog.get_service("im_injection") is not None


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(CatalogError, match="not found"):
        ServiceCatalog.load(tmp_path / "nope.json")


def test_invalid_json_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(CatalogError, match="not valid JSON"):
        ServiceCatalog.load(path)


def test_schema_failure_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": "1", "services": "nope"}), encoding="utf-8")
    with pytest.raises(CatalogError, match="schema"):
        ServiceCatalog.load(path)


def test_empty_services_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    path.write_text(
        json.dumps({"version": "1", "services": [], "known_medications": []}),
        encoding="utf-8",
    )
    with pytest.raises(CatalogError, match="at least one service"):
        ServiceCatalog.load(path)


def test_lookup_medication_exact_alias_and_substring(catalog: ServiceCatalog) -> None:
    assert catalog.lookup_medication("Ceftriaxone").name == "ceftriaxone"
    assert catalog.lookup_medication("Rocephin").name == "ceftriaxone"
    assert catalog.lookup_medication("Ceftriaxone sodium").name == "ceftriaxone"
    assert catalog.lookup_medication("") is None
    assert catalog.lookup_medication("zorvaxetil") is None


def test_match_im_injection(catalog: ServiceCatalog) -> None:
    match = catalog.match(make_item("ceftriaxone"))
    assert match.catalog_matched is True
    assert match.service_id == "im_injection"
    assert match.home_deliverable is True
    assert match.requires_doctor_signoff is False
    assert match.medication_known is True
    assert match.risk_class == RiskClass.LOW


def test_match_subcutaneous(catalog: ServiceCatalog) -> None:
    item = make_item(
        "vitamin b12",
        route=Route.SUBCUTANEOUS,
        service=ImpliedService.INJECTION,
    )
    match = catalog.match(item)
    assert match.service_id == "sc_injection"
    assert match.requires_nurse is True


def test_match_iv_infusion_requires_signoff(catalog: ServiceCatalog) -> None:
    item = make_item("vancomycin", route=Route.IV, service=ImpliedService.INFUSION)
    match = catalog.match(item)
    assert match.service_id == "iv_infusion"
    assert match.requires_doctor_signoff is True
    assert match.medication_high_risk is True
    assert match.risk_class == RiskClass.HIGH


def test_match_oral_dropoff(catalog: ServiceCatalog) -> None:
    item = make_item("amoxicillin", route=Route.ORAL, service=ImpliedService.NONE)
    match = catalog.match(item)
    assert match.service_id == "oral_med_dropoff"
    assert match.home_deliverable is True


def test_match_lab_draw(catalog: ServiceCatalog) -> None:
    item = RxItem(
        medication_name="CBC",
        route=Route.UNKNOWN,
        implied_service=ImpliedService.LAB_DRAW,
        confidence=0.9,
    )
    match = catalog.match(item)
    assert match.service_id == "lab_draw"
    assert match.medication_known is False
    assert match.catalog_matched is True


def test_match_chemo_by_medication_name_not_generic_iv(catalog: ServiceCatalog) -> None:
    item = make_item("cisplatin", route=Route.IV, service=ImpliedService.INFUSION)
    match = catalog.match(item)
    assert match.service_id == "chemo_infusion"
    assert match.home_deliverable is False
    assert match.medication_high_risk is True


def test_match_unknown_medication_still_maps_service(catalog: ServiceCatalog) -> None:
    item = make_item("zorvaxetil", route=Route.ORAL, service=ImpliedService.NONE)
    match = catalog.match(item)
    assert match.catalog_matched is True
    assert match.service_id == "oral_med_dropoff"
    assert match.medication_known is False


def test_unmatched_when_route_and_service_do_not_fit(catalog: ServiceCatalog) -> None:
    item = RxItem(
        medication_name="mystery",
        route=Route.UNKNOWN,
        implied_service=ImpliedService.NONE,
        confidence=0.9,
    )
    match = catalog.match(item)
    assert match.catalog_matched is False
    assert match.service_id is None
    assert match.medication_known is False
    assert match.risk_class == RiskClass.UNKNOWN


def test_controlled_flag_from_medication_row(catalog: ServiceCatalog) -> None:
    item = make_item("oxycodone", route=Route.ORAL, service=ImpliedService.NONE)
    match = catalog.match(item)
    assert match.medication_controlled is True
    assert match.medication_known is True


def test_alias_enoxaparin_is_high_risk(catalog: ServiceCatalog) -> None:
    item = make_item("Lovenox", route=Route.SUBCUTANEOUS, service=ImpliedService.INJECTION)
    match = catalog.match(item)
    assert match.matched_medication == "enoxaparin"
    assert match.medication_high_risk is True
    assert match.service_id == "sc_injection"
