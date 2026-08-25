"""health_check: run FieldExtractors against a canary and flag OK / BROKEN."""

from __future__ import annotations

from typing import Any, Iterable

from rxsafety.extract.field import FieldExtractor, as_text
from rxsafety.models import (
    FieldHealth,
    FieldStatus,
    Golden,
    GoldenExpectation,
    HealthReport,
    RawSource,
    isoformat,
    utcnow,
)


CONFIDENCE_COLLAPSE = 0.3


def health_check(
    source: str,
    extractors: Iterable[FieldExtractor],
    canary_raw: dict[str, Any] | RawSource,
    *,
    golden: Golden | None = None,
    identifier: str = "",
) -> HealthReport:
    """Run every extractor. A field is BROKEN when its contract or golden fails."""

    fields: list[FieldHealth] = []
    relevant = [ext for ext in extractors if ext.config.source == source]
    drug = identifier or (golden.identifier if golden else "")
    for ext in relevant:
        located = ext.locate(canary_raw)
        expectation = None
        if golden is not None:
            expectation = golden.fields.get(ext.field_name)
        required = bool(expectation.must_exist) if expectation else ext.config.contract.required
        contract = ext.check_contract(located, required_override=required)
        status, reason = _evaluate(ext, located, contract, expectation)
        fields.append(
            FieldHealth(
                field_name=ext.field_name,
                status=status,
                reason=reason,
                path_used=located.path_used,
                confidence=located.confidence,
                preview=(located.text or "")[:180],
            )
        )
    healthy = all(item.status == FieldStatus.OK for item in fields)
    return HealthReport(
        source=source,
        identifier=drug,
        fields=fields,
        healthy=healthy,
        checked_at=isoformat(utcnow()),
    )


def _evaluate(
    ext: FieldExtractor,
    located: Any,
    contract: Any,
    expectation: GoldenExpectation | None,
) -> tuple[FieldStatus, str]:
    if not contract.ok:
        return FieldStatus.BROKEN, contract.reason
    if expectation is None:
        if located.confidence < CONFIDENCE_COLLAPSE and not located.empty:
            return FieldStatus.BROKEN, "confidence collapsed"
        return FieldStatus.OK, "ok"
    text = located.text or as_text(located.value)
    if expectation.must_exist and located.empty:
        return FieldStatus.BROKEN, "golden expects a non-empty value"
    if expectation.must_exist and expectation.min_chars and len(text) < expectation.min_chars:
        return FieldStatus.BROKEN, f"golden min_chars={expectation.min_chars} not met"
    if expectation.contains_any and text:
        blob = text.lower()
        if not any(token.lower() in blob for token in expectation.contains_any):
            return FieldStatus.BROKEN, "golden contains_any tokens missing"
    if expectation.must_exist and located.confidence < CONFIDENCE_COLLAPSE:
        return FieldStatus.BROKEN, "confidence collapsed"
    if expectation.allowed_values:
        tokens = [text] if text else []
        if isinstance(located.value, list):
            tokens = [str(v) for v in located.value]
        if tokens and not any(token in expectation.allowed_values for token in tokens):
            return FieldStatus.BROKEN, "value not in golden allowed_values"
    return FieldStatus.OK, "ok"
