from __future__ import annotations

import json
import math

import pytest
from hypothesis import HealthCheck, assume, given, settings, strategies as st

from rxtriage.audit import hash_text
from rxtriage.catalog import ServiceCatalog, _has_phrase, _norm
from rxtriage.extract import (
    HEADER_RE,
    ILLEGIBLE_RE,
    LAB_RE,
    extract_text_offline,
    _items_from_model_json,
    _parse_json_payload,
)
from rxtriage.models import Action, ImpliedService, RiskClass, Route, RxItem, ServiceMatch
from rxtriage.pipeline import build_summary
from rxtriage.triage import _BLANK_NAMES, decide, decide_all

SAFE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), max_codepoint=0x10FFFF),
    max_size=200,
)
SAFE_NAME = st.text(
    alphabet=st.characters(
        whitelist_categories=("L", "N"),
        whitelist_characters=" -",
    ),
    min_size=1,
    max_size=40,
).filter(
    lambda s: s.strip()
    and s.strip()[0].isalpha()
    and s.strip()[-1].isalnum()
    and s.strip().lower() not in _BLANK_NAMES
)

settings.register_profile(
    "rxtriage",
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
settings.load_profile("rxtriage")


@given(SAFE_TEXT)
def test_hash_text_is_stable_hex(text: str) -> None:
    digest = hash_text(text)
    assert digest == hash_text(text)
    assert len(digest) == 64
    int(digest, 16)


@given(SAFE_TEXT)
def test_offline_parser_never_throws_and_bounds_confidence(text: str) -> None:
    items = extract_text_offline(text, known_names=["ceftriaxone", "amoxicillin", "vancomycin"])
    assert isinstance(items, list)
    for item in items:
        assert isinstance(item, RxItem)
        assert 0.0 <= item.confidence <= 1.0
        assert item.medication_name is not None
        assert item.route in Route
        assert item.implied_service in ImpliedService


@given(SAFE_TEXT)
def test_json_payload_parser_always_returns_dict(text: str) -> None:
    payload = _parse_json_payload(text)
    assert isinstance(payload, dict)
    items = _items_from_model_json(text, fallback_text="fallback")
    assert items
    assert all(isinstance(i, RxItem) for i in items)


@given(
    name=SAFE_NAME,
    conf=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_valid_model_json_round_trips_name_and_confidence(name: str, conf: float) -> None:
    body = json.dumps(
        {
            "items": [
                {
                    "medication_name": name,
                    "confidence": conf,
                    "route": "oral",
                    "implied_service": "none",
                }
            ]
        }
    )
    items = _items_from_model_json(body, fallback_text="x")
    assert len(items) == 1
    assert items[0].medication_name == name.strip()
    assert items[0].confidence == pytest.approx(conf)


@given(SAFE_TEXT)
def test_catalog_lookup_never_throws_on_arbitrary_text(catalog: ServiceCatalog, text: str) -> None:
    result = catalog.lookup_medication(text)
    if result is not None:
        assert result.name
        assert result.risk_class in RiskClass


@given(st.sampled_from(["ceftriaxone", "Rocephin", "amoxicillin", "oxycodone", "ns"]))
def test_catalog_exact_names_and_aliases_resolve(catalog: ServiceCatalog, query: str) -> None:
    med = catalog.lookup_medication(query)
    assert med is not None


@given(left=SAFE_TEXT, right=SAFE_TEXT)
def test_norm_is_idempotent_and_lowercase(left: str, right: str) -> None:
    n = _norm(left)
    assert n == _norm(n)
    assert n == n.lower()
    assert "  " not in n
    assert _has_phrase(left, "") is False
    # Phrase match is conservative: a needle longer than the haystack cannot hit.
    if len(_norm(right)) > len(_norm(left)) + 5:
        assert _has_phrase(_norm(left), _norm(right)) is False or _norm(right) == _norm(left)


@given(
    confidence=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
    name=SAFE_TEXT,
    route=st.sampled_from(list(Route)),
    service=st.sampled_from(list(ImpliedService)),
    controlled=st.booleans(),
    high_risk=st.booleans(),
    home=st.booleans(),
    known=st.booleans(),
    matched=st.booleans(),
    signoff_required=st.booleans(),
    signoff_present=st.booleans(),
    risk=st.sampled_from(list(RiskClass)),
    threshold=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_decide_never_auto_approves_clinical_risk(
    confidence: float,
    name: str,
    route: Route,
    service: ImpliedService,
    controlled: bool,
    high_risk: bool,
    home: bool,
    known: bool,
    matched: bool,
    signoff_required: bool,
    signoff_present: bool,
    risk: RiskClass,
    threshold: float,
) -> None:
    item = RxItem(
        medication_name=name,
        route=route,
        implied_service=service,
        confidence=confidence,
    )
    match = ServiceMatch(
        service_id="svc" if matched else None,
        service_name="svc" if matched else None,
        catalog_matched=matched,
        home_deliverable=home,
        requires_doctor_signoff=signoff_required,
        risk_class=risk,
        medication_known=known,
        medication_controlled=controlled,
        medication_high_risk=high_risk,
    )
    decision = decide(
        item,
        match,
        low_confidence_threshold=threshold,
        doctor_signoff_present=signoff_present,
    )
    assert decision.action in Action
    assert 0.0 <= decision.confidence <= 1.0
    if decision.action != Action.DELIVER_NOW:
        return
    assert item.confidence >= threshold
    assert not match.medication_controlled
    assert not match.medication_high_risk
    assert match.catalog_matched
    assert match.home_deliverable
    assert match.risk_class == RiskClass.LOW
    if item.implied_service != ImpliedService.LAB_DRAW:
        assert item.medication_name.strip().lower() not in _BLANK_NAMES
        assert match.medication_known
    if item.implied_service in {ImpliedService.INJECTION, ImpliedService.INFUSION}:
        assert item.route != Route.UNKNOWN
    if match.requires_doctor_signoff or item.implied_service == ImpliedService.INFUSION:
        assert signoff_present


@given(
    n=st.integers(min_value=0, max_value=30),
    conf=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
)
def test_decide_all_length_and_pairing(n: int, conf: float) -> None:
    items = [
        RxItem(medication_name=f"med-{i}", route=Route.ORAL, implied_service=ImpliedService.NONE, confidence=conf)
        for i in range(n)
    ]
    matches = [
        ServiceMatch(
            catalog_matched=True,
            home_deliverable=True,
            risk_class=RiskClass.LOW,
            medication_known=True,
            service_id="oral_med_dropoff",
            service_name="Oral drop-off",
        )
        for _ in range(n)
    ]
    decisions = decide_all(items, matches)
    assert len(decisions) == n
    summary = build_summary(decisions)
    assert isinstance(summary, str)
    if n == 0:
        assert "No items extracted" in summary
    elif conf < 0.7:
        assert all(d.action == Action.NEEDS_DOCTOR_REVIEW for d in decisions)
    else:
        assert all(d.action == Action.DELIVER_NOW for d in decisions)


@given(SAFE_NAME)
def test_plain_oral_line_with_known_name_extracts_it(name: str) -> None:
    assume(not HEADER_RE.match(name.strip()))
    assume(not ILLEGIBLE_RE.search(name))
    assume(not LAB_RE.search(name))
    line = f"{name} 500 mg oral daily"
    items = extract_text_offline(line, known_names=[name])
    assert items
    assert any(_norm(i.medication_name) == _norm(name) for i in items)


@given(st.floats(allow_nan=True, allow_infinity=True))
def test_rxitem_confidence_numeric_domain(value: float) -> None:
    if isinstance(value, bool) or math.isnan(value) or math.isinf(value) or not 0.0 <= value <= 1.0:
        with pytest.raises(Exception):
            RxItem(medication_name="x", confidence=value)
    else:
        item = RxItem(medication_name="x", confidence=value)
        assert 0.0 <= item.confidence <= 1.0
