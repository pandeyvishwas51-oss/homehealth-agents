"""Property-based tests for parsers, scorers, and template policy."""

from __future__ import annotations

import json
import math
import string

import pytest
from hypothesis import assume, given, settings, strategies as st
from pydantic import ValidationError

from carenote.agent import contains_forbidden_clinical, extract_json_object
from carenote.models import KNOWN_SERVICES, Vitals
from carenote.structure import (
    DEFAULT_VITAL_BANDS,
    VITAL_FIELD_NAMES,
    celsius_to_fahrenheit,
    flag_vital_ranges,
    is_in_band,
    is_present,
    merge_vitals,
    parse_vitals_from_notes,
    structure_visit,
)

from tests.conftest import make_med, make_visit

_FINITE = dict(allow_nan=False, allow_infinity=False)
_SAFE_TEXT = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),
        max_codepoint=0x10FFFF,
    ),
    max_size=300,
)


@given(st.floats(min_value=-200.0, max_value=200.0, **_FINITE))
@settings(max_examples=80, deadline=None)
def test_celsius_matches_formula(celsius: float):
    assert celsius_to_fahrenheit(celsius) == round((celsius * 9.0 / 5.0) + 32.0, 1)


@given(
    st.floats(min_value=-1e6, max_value=1e6, **_FINITE),
    st.floats(min_value=-1e6, max_value=1e6, **_FINITE),
    st.floats(min_value=-1e6, max_value=1e6, **_FINITE),
)
@settings(max_examples=80, deadline=None)
def test_is_in_band_matches_inclusive_compare(value: float, low: float, high: float):
    assume(low <= high)
    assert is_in_band(value, low, high) is (low <= value <= high)


@given(_SAFE_TEXT)
@settings(max_examples=60, deadline=None)
def test_parse_vitals_never_raises_on_text(notes: str):
    vitals = parse_vitals_from_notes(notes)
    assert isinstance(vitals, Vitals)
    for name in VITAL_FIELD_NAMES:
        value = getattr(vitals, name)
        if value is not None:
            assert math.isfinite(float(value))


@given(
    st.integers(min_value=90, max_value=180),
    st.integers(min_value=50, max_value=120),
)
@settings(max_examples=40, deadline=None)
def test_parse_last_ascii_bp_wins(first_sys: int, second_sys: int):
    notes = f"Yesterday BP {first_sys}/80. Today BP {second_sys}/70."
    vitals = parse_vitals_from_notes(notes)
    assert vitals.systolic_mmhg == second_sys
    assert vitals.diastolic_mmhg == 70


@given(
    st.one_of(st.none(), st.integers(min_value=40, max_value=180)),
    st.one_of(st.none(), st.integers(min_value=40, max_value=180)),
    st.one_of(st.none(), st.integers(min_value=40, max_value=140)),
    st.one_of(st.none(), st.integers(min_value=40, max_value=140)),
)
@settings(max_examples=60, deadline=None)
def test_merge_vitals_structured_wins(left_sys, right_sys, left_hr, right_hr):
    left = Vitals(systolic_mmhg=left_sys, heart_rate_bpm=left_hr)
    right = Vitals(systolic_mmhg=right_sys, heart_rate_bpm=right_hr)
    merged = merge_vitals(left, right)
    assert merged.systolic_mmhg == (left_sys if left_sys is not None else right_sys)
    assert merged.heart_rate_bpm == (left_hr if left_hr is not None else right_hr)


@given(st.sampled_from(VITAL_FIELD_NAMES))
@settings(max_examples=20, deadline=None)
def test_in_band_value_is_not_flagged(name: str):
    low, high = DEFAULT_VITAL_BANDS[name]
    mid = (low + high) / 2.0
    if name in {"systolic_mmhg", "diastolic_mmhg", "heart_rate_bpm", "respiratory_rate"}:
        mid = int(mid)
    flags = flag_vital_ranges(Vitals.model_validate({name: mid}))
    assert flags == []


@given(
    st.sampled_from(VITAL_FIELD_NAMES),
    st.floats(min_value=0.1, max_value=50.0, **_FINITE),
)
@settings(max_examples=40, deadline=None)
def test_below_band_is_flagged(name: str, delta: float):
    low, high = DEFAULT_VITAL_BANDS[name]
    raw = low - delta
    if name in {"systolic_mmhg", "diastolic_mmhg", "heart_rate_bpm", "respiratory_rate"}:
        raw = int(math.floor(raw))
        assume(raw < low)
    flags = flag_vital_ranges(Vitals.model_validate({name: raw}))
    assert len(flags) == 1
    assert flags[0].code == "out_of_range"
    assert flags[0].field == name


@given(_SAFE_TEXT)
@settings(max_examples=50, deadline=None)
def test_extract_json_never_raises(text: str):
    result = extract_json_object(text)
    assert result is None or isinstance(result, dict)


@given(
    st.dictionaries(
        st.text(
            alphabet=string.ascii_letters + string.digits + "_",
            min_size=1,
            max_size=12,
        ),
        st.one_of(
            st.integers(min_value=-10_000, max_value=10_000),
            st.text(max_size=40),
            st.booleans(),
            st.none(),
        ),
        max_size=8,
    )
)
@settings(max_examples=50, deadline=None)
def test_extract_json_roundtrip_objects(data: dict):
    dumped = json.dumps(data)
    assert extract_json_object(dumped) == data
    assert extract_json_object("prefix " + dumped + " suffix") == data


@given(
    st.sampled_from(
        (
            "diagnos",
            "you have",
            "prescribe",
            "increase your dose",
            "stop taking",
            "new prescription",
            "change the prescription",
            "i prescribe",
        )
    ),
    st.text(max_size=20),
    st.text(max_size=20),
)
@settings(max_examples=40, deadline=None)
def test_forbidden_clinical_tokens_detected(token: str, prefix: str, suffix: str):
    assert contains_forbidden_clinical(prefix + token + suffix) is True


@given(st.one_of(st.none(), st.just(""), st.just("   "), st.just([]), st.just({})))
@settings(max_examples=20, deadline=None)
def test_is_present_emptyish_is_false(value):
    assert is_present(value) is False


@given(st.text(min_size=1, max_size=80).filter(lambda s: s.strip()))
@settings(max_examples=40, deadline=None)
def test_structure_visit_never_crashes_on_valid_notes(notes: str):
    visit = make_visit(notes=notes)
    result = structure_visit(visit)
    assert result.visit is visit
    assert isinstance(result.vitals, Vitals)
    codes = {flag.code for flag in result.flags}
    assert codes <= {"missing_required", "out_of_range"}


@given(st.sampled_from(sorted(KNOWN_SERVICES)))
@settings(max_examples=12, deadline=None)
def test_structure_visit_every_known_service(service: str):
    visit = make_visit(
        service=service,
        medications=[make_med()] if service in {"injection", "infusion"} else [],
        wound_site="left heel" if service == "wound_care" else None,
        specimens=["cbc"] if service == "blood_draw" else [],
        notes="Home visit completed. Patient sitting. Site reviewed.",
    )
    result = structure_visit(visit)
    assert result.visit.service == service


@given(st.text(min_size=1, max_size=24).filter(lambda s: s.strip() and s not in KNOWN_SERVICES))
@settings(max_examples=30, deadline=None)
def test_visit_rejects_unknown_service(junk: str):
    with pytest.raises(ValidationError):
        make_visit(service=junk)


@given(st.text(min_size=1, max_size=12).filter(lambda s: not s.strip().lstrip("+-").isdigit()))
@settings(max_examples=20, deadline=None)
def test_vitals_reject_non_numeric_strings(junk: str):
    assume(junk.strip().lower() not in {"nan", "inf", "+inf", "-inf"})
    with pytest.raises(ValidationError):
        Vitals(heart_rate_bpm=junk)
