"""Cited, versioned drug-safety records. Every fact carries a source cite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any


DISCLAIMER = (
    "Information tooling, not a medical device. Not for clinical use without "
    "validation. Every fact cites a public FDA or NIH source. A clinician "
    "makes the call; this engine informs and escalates. No patient records "
    "are stored."
)

LIVE_ENV = "RXSAFETY_LIVE"
ENABLED_ENV = "RXTRIAGE_RXSAFETY"


class Severity(str, Enum):
    MINOR = "minor"
    MODERATE = "moderate"
    MAJOR = "major"


class HomeCareLevel(str, Enum):
    HOME_OK = "home_ok"
    NURSE_SUPERVISED = "nurse_supervised"
    CLINICIAN_ONLY = "clinician_only"
    NOT_HOME = "not_home"


class FieldStatus(str, Enum):
    OK = "ok"
    BROKEN = "broken"


class RepairStatus(str, Enum):
    HEALED = "healed"
    ESCALATED = "escalated"


HOME_CARE_RANK = {
    HomeCareLevel.HOME_OK: 0,
    HomeCareLevel.NURSE_SUPERVISED: 1,
    HomeCareLevel.CLINICIAN_ONLY: 2,
    HomeCareLevel.NOT_HOME: 3,
}

SEVERITY_RANK = {
    Severity.MINOR: 0,
    Severity.MODERATE: 1,
    Severity.MAJOR: 2,
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def isoformat(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {k: to_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return isoformat(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class Cite:
    source: str
    url: str
    section: str
    retrieved_at: str

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class CitedText:
    text: str
    cite: Cite
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class BoxedWarning:
    present: bool
    text: str
    cite: Cite
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class Interaction:
    with_drug: str
    severity: Severity
    mechanism: str
    cite: Cite
    confidence: float = 0.7

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class Administration:
    route: str
    requires_infusion: bool
    requires_monitoring: bool
    cite: Cite
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class HomeCareSuitability:
    level: HomeCareLevel
    reasons: list[str]
    cites: list[Cite]
    confidence: float = 0.8

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class Recall:
    classification: str
    status: str
    reason: str
    cite: Cite
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class PipelineStep:
    stage: str
    ok: bool
    detail: str
    ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class DrugSafetyCard:
    rxcui: str
    name: str
    resolved_from: str
    boxed_warning: BoxedWarning
    contraindications: list[CitedText]
    interactions: list[Interaction]
    administration: Administration
    home_care_suitability: HomeCareSuitability
    recalls: list[Recall]
    confidence: dict[str, float]
    knowledge_version: str
    retrieved_at: str
    live: bool = False
    pipeline: list[PipelineStep] = field(default_factory=list)
    notices: list[str] = field(default_factory=lambda: [DISCLAIMER])
    extractor_versions: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class RawSource:
    source: str
    identifier: str
    url: str
    retrieved_at: str
    payload: dict[str, Any]
    live: bool
    fixture_path: str | None = None

    def document(self) -> dict[str, Any]:
        """Inner record for label-like payloads (results[0]) else the payload itself."""
        payload = self.payload
        if isinstance(payload, dict):
            results = payload.get("results")
            if isinstance(results, list) and results and isinstance(results[0], dict):
                return results[0]
        return payload if isinstance(payload, dict) else {}

    def records(self) -> list[dict[str, Any]]:
        payload = self.payload
        if isinstance(payload, dict):
            results = payload.get("results")
            if isinstance(results, list):
                return [r for r in results if isinstance(r, dict)]
        return [self.document()] if self.document() else []

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class ContractSpec:
    value_type: str = "text_list"  # text | text_list | enum | any
    required: bool = False
    min_chars: int = 0
    allowed_values: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ContractSpec:
        if not data:
            return cls()
        allowed = data.get("allowed_values") or []
        if not isinstance(allowed, list):
            allowed = []
        return cls(
            value_type=str(data.get("value_type") or "text_list"),
            required=bool(data.get("required", False)),
            min_chars=int(data.get("min_chars") or 0),
            allowed_values=[str(v) for v in allowed],
        )


@dataclass
class FieldExtractorConfig:
    field_name: str
    source: str
    locator_kind: str
    locator: str
    aliases: list[str] = field(default_factory=list)
    version: int = 1
    semantic_signature: list[str] = field(default_factory=list)
    contract: ContractSpec = field(default_factory=ContractSpec)
    known_good_preview: str = ""
    document_root: str = "results.0"

    def to_dict(self) -> dict[str, Any]:
        payload = to_jsonable(self)
        payload["contract"] = self.contract.to_dict()
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FieldExtractorConfig:
        contract_raw = data.get("contract")
        contract = (
            contract_raw
            if isinstance(contract_raw, ContractSpec)
            else ContractSpec.from_dict(contract_raw if isinstance(contract_raw, dict) else None)
        )
        aliases = data.get("aliases") or []
        signature = data.get("semantic_signature") or []
        return cls(
            field_name=str(data["field_name"]),
            source=str(data["source"]),
            locator_kind=str(data.get("locator_kind") or "json_key"),
            locator=str(data["locator"]),
            aliases=[str(a) for a in aliases] if isinstance(aliases, list) else [],
            version=int(data.get("version") or 1),
            semantic_signature=[str(s) for s in signature] if isinstance(signature, list) else [],
            contract=contract,
            known_good_preview=str(data.get("known_good_preview") or ""),
            document_root=str(data.get("document_root") or "results.0"),
        )


@dataclass
class LocateResult:
    value: Any
    path_used: str | None
    confidence: float
    empty: bool
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class ContractResult:
    ok: bool
    reason: str
    empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class FieldHealth:
    field_name: str
    status: FieldStatus
    reason: str
    path_used: str | None
    confidence: float
    preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class HealthReport:
    source: str
    identifier: str
    fields: list[FieldHealth]
    healthy: bool
    checked_at: str

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class RepairEvidence:
    method: str
    candidates: list[dict[str, Any]]
    chosen: str | None
    last_known_good_preview: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class RepairRecord:
    broken_field: str
    source: str
    status: RepairStatus
    old_config: dict[str, Any]
    new_config: dict[str, Any] | None
    evidence: RepairEvidence
    timestamp: str
    version: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class GoldenExpectation:
    must_exist: bool = False
    min_chars: int = 0
    contains_any: list[str] = field(default_factory=list)
    allowed_values: list[str] = field(default_factory=list)
    content_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GoldenExpectation:
        contains = data.get("contains_any") or []
        allowed = data.get("allowed_values") or []
        return cls(
            must_exist=bool(data.get("must_exist", False)),
            min_chars=int(data.get("min_chars") or 0),
            contains_any=[str(s) for s in contains] if isinstance(contains, list) else [],
            allowed_values=[str(s) for s in allowed] if isinstance(allowed, list) else [],
            content_preview=str(data.get("content_preview") or ""),
        )


@dataclass
class Golden:
    identifier: str
    source: str
    fields: dict[str, GoldenExpectation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "identifier": self.identifier,
            "source": self.source,
            "fields": {k: v.to_dict() for k, v in self.fields.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Golden:
        raw_fields = data.get("fields") or {}
        fields = {
            str(name): GoldenExpectation.from_dict(spec if isinstance(spec, dict) else {})
            for name, spec in raw_fields.items()
        }
        return cls(
            identifier=str(data["identifier"]),
            source=str(data["source"]),
            fields=fields,
        )


@dataclass
class TriageFinding:
    drug: str
    home_care_level: HomeCareLevel
    action: str
    reasons: list[str]
    interactions: list[Interaction]
    card_version: str
    cites: list[Cite]

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)


@dataclass
class SafetyTriageReport:
    findings: list[TriageFinding]
    overall_action: str
    summary: str
    notices: list[str] = field(default_factory=lambda: [DISCLAIMER])
    live: bool = False

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self)
