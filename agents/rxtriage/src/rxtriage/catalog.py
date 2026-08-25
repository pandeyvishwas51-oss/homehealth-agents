"""Load and query the editable home-service catalog."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from rxtriage.models import ImpliedService, RiskClass, Route, RxItem, ServiceMatch

# Phrase matches shorter than this treat aliases like "ns" as a substring of
# unrelated names ("cons", "insulin", "ondansetron"). Exact alias match still wins.
_MIN_PHRASE_LEN = 3

DEFAULT_CATALOG_PATH = Path(__file__).with_name("service_catalog.json")


class CatalogError(Exception):
    """Catalog file is missing, unreadable, or fails schema checks."""


class MedicationDef(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)
    risk_class: RiskClass


class ServiceDef(BaseModel):
    id: str
    name: str
    implied_service: ImpliedService
    routes: list[Route] = Field(default_factory=list)
    home_deliverable: bool
    requires_nurse: bool
    requires_doctor_signoff: bool
    risk_class: RiskClass
    medication_names: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


class CatalogData(BaseModel):
    version: str
    low_confidence_threshold: float = Field(ge=0.0, le=1.0, default=0.7)
    description: str = ""
    services: list[ServiceDef]
    known_medications: list[MedicationDef]


def _norm(value: str) -> str:
    return " ".join(value.lower().split())


def _has_phrase(haystack: str, needle: str) -> bool:
    """True when needle appears in haystack as a whole-token phrase."""
    if not needle:
        return False
    pattern = r"(?<!\w)" + re.escape(needle) + r"(?!\w)"
    return re.search(pattern, haystack) is not None


def _reject_duplicate_catalog_rows(data: CatalogData) -> None:
    seen_ids: set[str] = set()
    for service in data.services:
        sid = service.id.strip()
        if not sid:
            raise CatalogError("Catalog service ids must be non-empty.")
        if sid in seen_ids:
            raise CatalogError(f"Duplicate service id: {sid}")
        seen_ids.add(sid)

    seen_meds: set[str] = set()
    for med in data.known_medications:
        key = _norm(med.name)
        if not key:
            raise CatalogError("Catalog medication names must be non-empty.")
        labels = [key, *(_norm(alias) for alias in med.aliases)]
        for label in labels:
            if not label:
                continue
            if label in seen_meds:
                raise CatalogError(f"Duplicate medication name or alias: {label}")
            seen_meds.add(label)


class ServiceCatalog:
    def __init__(self, data: CatalogData, path: Path | None = None) -> None:
        self.data = data
        self.path = path
        self.low_confidence_threshold = data.low_confidence_threshold

    @classmethod
    def load(cls, path: str | Path | None = None) -> ServiceCatalog:
        catalog_path = Path(path) if path is not None else DEFAULT_CATALOG_PATH
        if not catalog_path.is_file():
            raise CatalogError(f"Catalog not found: {catalog_path}")
        try:
            raw_text = catalog_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise CatalogError(f"Catalog is not valid UTF-8: {catalog_path}") from exc
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise CatalogError(f"Catalog is not valid JSON: {catalog_path}") from exc
        if not isinstance(raw, dict):
            raise CatalogError(f"Catalog JSON must be an object: {catalog_path}")
        try:
            data = CatalogData.model_validate(raw)
        except Exception as exc:  # pydantic ValidationError
            raise CatalogError(f"Catalog failed schema checks: {exc}") from exc
        if not data.services:
            raise CatalogError("Catalog must list at least one service.")
        _reject_duplicate_catalog_rows(data)
        return cls(data, catalog_path)

    def medication_names(self) -> list[str]:
        names: list[str] = []
        for med in self.data.known_medications:
            names.append(med.name)
            names.extend(med.aliases)
        return names

    def lookup_medication(self, name: str) -> MedicationDef | None:
        if not isinstance(name, str):
            raise TypeError(f"medication name must be a str, not {type(name).__name__}")
        key = _norm(name)
        if not key:
            return None
        indexed: list[tuple[MedicationDef, list[str]]] = []
        for med in self.data.known_medications:
            candidates = [_norm(med.name), *(_norm(alias) for alias in med.aliases)]
            indexed.append((med, candidates))
            if key in candidates:
                return med
        # Phrase match after every exact name/alias has been tried. "Ceftriaxone
        # sodium" still matches ceftriaxone; "ns" no longer matches ondansetron.
        for med, candidates in indexed:
            for candidate in candidates:
                if not candidate:
                    continue
                if len(candidate) >= _MIN_PHRASE_LEN and _has_phrase(key, candidate):
                    return med
                if len(key) >= _MIN_PHRASE_LEN and _has_phrase(candidate, key):
                    return med
        return None

    def get_service(self, service_id: str) -> ServiceDef | None:
        for service in self.data.services:
            if service.id == service_id:
                return service
        return None

    def match(self, item: RxItem) -> ServiceMatch:
        med = self.lookup_medication(item.medication_name)
        med_risk = med.risk_class if med is not None else RiskClass.UNKNOWN
        service = self._select_service(item, med)
        if service is None:
            return ServiceMatch(
                catalog_matched=False,
                medication_known=med is not None,
                medication_controlled=med_risk == RiskClass.CONTROLLED,
                medication_high_risk=med_risk == RiskClass.HIGH,
                matched_medication=med.name if med is not None else None,
                risk_class=med_risk,
            )
        return self._to_match(service, med)

    def _select_service(self, item: RxItem, med: MedicationDef | None) -> ServiceDef | None:
        med_key = _norm(med.name) if med is not None else _norm(item.medication_name)

        # Medication-specific rows win (e.g. chemo is not a generic IV).
        if med_key:
            for service in self.data.services:
                named = {_norm(n) for n in service.medication_names}
                if med_key in named:
                    return service

        for service in self.data.services:
            if service.medication_names:
                continue
            service_ok = service.implied_service == item.implied_service
            route_ok = (not service.routes) or (item.route in service.routes)
            if service_ok and route_ok:
                return service
        return None

    def _to_match(self, service: ServiceDef, med: MedicationDef | None) -> ServiceMatch:
        med_risk = med.risk_class if med is not None else RiskClass.UNKNOWN
        return ServiceMatch(
            service_id=service.id,
            service_name=service.name,
            catalog_matched=True,
            home_deliverable=service.home_deliverable,
            requires_nurse=service.requires_nurse,
            requires_doctor_signoff=service.requires_doctor_signoff,
            risk_class=service.risk_class,
            constraints=list(service.constraints),
            medication_known=med is not None,
            medication_controlled=med_risk == RiskClass.CONTROLLED,
            medication_high_risk=med_risk == RiskClass.HIGH,
            matched_medication=med.name if med is not None else None,
        )
