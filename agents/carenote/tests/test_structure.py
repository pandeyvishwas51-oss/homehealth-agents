"""Full coverage for deterministic parsing, required fields, and vital bands."""

from __future__ import annotations

import json

import pytest

from carenote.models import Visit, Vitals
from carenote.structure import (
    DEFAULT_VITAL_BANDS,
    VITAL_FIELD_NAMES,
    _BP_RE,
    _last_group,
    celsius_to_fahrenheit,
    fields_filled_from_notes,
    flag_vital_ranges,
    is_in_band,
    is_present,
    lookup_value,
    merge_vitals,
    missing_required,
    parse_vitals_from_notes,
    structure_visit,
)

from tests.conftest import FIXTURES, SAMPLES, make_med, make_visit, make_vitals


def _notes(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_celsius_to_fahrenheit():
    assert celsius_to_fahrenheit(37.0) == 98.6
    assert celsius_to_fahrenheit(0.0) == 32.0
    assert celsius_to_fahrenheit(100.0) == 212.0


def test_parse_empty_and_blank_notes():
    assert parse_vitals_from_notes("").recorded_fields() == []
    assert parse_vitals_from_notes(_notes("notes_no_vitals.txt")).recorded_fields() == []


def test_parse_last_bp_wins_from_fixture():
    vitals = parse_vitals_from_notes(_notes("notes_vitals.txt"))
    assert vitals.systolic_mmhg == 122
    assert vitals.diastolic_mmhg == 80
    assert vitals.heart_rate_bpm == 76
    assert vitals.temperature_f == 98.6
    assert vitals.spo2_percent == 97.0
    assert vitals.respiratory_rate == 16
    assert vitals.blood_glucose_mgdl == 110.0


def test_parse_celsius_and_mmhg_suffix():
    vitals = parse_vitals_from_notes(_notes("notes_celsius.txt"))
    assert vitals.temperature_f == 98.6
    assert vitals.heart_rate_bpm == 70
    assert vitals.spo2_percent == 98.0
    assert vitals.systolic_mmhg == 118
    assert vitals.diastolic_mmhg == 74


def test_parse_bp_dot_abbreviation():
    vitals = parse_vitals_from_notes("B.P. 130/85 sitting.")
    assert vitals.systolic_mmhg == 130
    assert vitals.diastolic_mmhg == 85


def test_parse_blood_pressure_words():
    vitals = parse_vitals_from_notes("Blood pressure: 110/70")
    assert vitals.systolic_mmhg == 110
    assert vitals.diastolic_mmhg == 70


def test_parse_hr_aliases():
    assert parse_vitals_from_notes("heart rate 88").heart_rate_bpm == 88
    assert parse_vitals_from_notes("Pulse 64").heart_rate_bpm == 64


def test_parse_temp_degree_f():
    assert parse_vitals_from_notes("reading 99.1 °F at the door").temperature_f == 99.1


def test_parse_temp_degree_c():
    assert parse_vitals_from_notes("reading 36.5 °C").temperature_f == pytest.approx(97.7)


def test_parse_bare_temp_fahrenheit_range():
    vitals = parse_vitals_from_notes("temp 98.2 no unit")
    assert vitals.temperature_f == 98.2


def test_parse_bare_temp_celsius_range():
    vitals = parse_vitals_from_notes("temp 36.6 no unit")
    assert vitals.temperature_f == pytest.approx(97.9)


def test_parse_bare_temp_ignored_when_out_of_both_ranges():
    vitals = parse_vitals_from_notes("temp 50 leftover")
    assert vitals.temperature_f is None


def test_parse_bare_temp_last_match_from_fixture():
    vitals = parse_vitals_from_notes(_notes("notes_bare_temp.txt"))
    # last token is 98.2 (F range), not 36.6
    assert vitals.temperature_f == 98.2


def test_parse_spo2_and_oxygen_sat_words():
    assert parse_vitals_from_notes("oxygen saturation 95").spo2_percent == 95.0
    assert parse_vitals_from_notes("O2 sat: 94%").spo2_percent == 94.0


def test_parse_rr_aliases():
    assert parse_vitals_from_notes("respiratory rate 18").respiratory_rate == 18
    assert parse_vitals_from_notes("respirations 14").respiratory_rate == 14


def test_parse_glucose_aliases():
    assert parse_vitals_from_notes("BGL 102").blood_glucose_mgdl == 102.0
    assert parse_vitals_from_notes("blood glucose 90").blood_glucose_mgdl == 90.0
    assert parse_vitals_from_notes("BG 88").blood_glucose_mgdl == 88.0


def test_last_group_returns_none_when_requested_groups_empty():
    matches = list(_BP_RE.finditer("120/80 mmHg"))
    assert matches
    assert _last_group(matches, 1, 2) is None
    assert _last_group(matches, 3) == "120"


def test_does_not_treat_date_as_blood_pressure():
    vitals = parse_vitals_from_notes("Visit date 2026/08/24. Feeling well.")
    assert vitals.systolic_mmhg is None
    assert vitals.diastolic_mmhg is None


def test_explicit_f_beats_celsius_when_both_present():
    vitals = parse_vitals_from_notes("temp 37.0 C then T 99.0 F")
    assert vitals.temperature_f == 99.0


def test_merge_structured_wins_over_parsed():
    structured = Vitals(systolic_mmhg=120, heart_rate_bpm=70)
    parsed = Vitals(systolic_mmhg=180, heart_rate_bpm=90, temperature_f=98.6)
    merged = merge_vitals(structured, parsed)
    assert merged.systolic_mmhg == 120
    assert merged.heart_rate_bpm == 70
    assert merged.temperature_f == 98.6


def test_merge_none_and_none():
    merged = merge_vitals(None, None)
    assert merged.recorded_fields() == []


def test_fields_filled_from_notes():
    structured = Vitals(systolic_mmhg=120)
    parsed = Vitals(systolic_mmhg=180, heart_rate_bpm=72, temperature_f=98.6)
    filled = fields_filled_from_notes(structured, parsed)
    assert filled == ["temperature_f", "heart_rate_bpm"]
    assert fields_filled_from_notes(None, parsed)[0] == "temperature_f"


def test_is_in_band_inclusive_edges():
    assert is_in_band(90.0, 90.0, 140.0) is True
    assert is_in_band(140.0, 90.0, 140.0) is True
    assert is_in_band(89.9, 90.0, 140.0) is False
    assert is_in_band(140.1, 90.0, 140.0) is False


def test_is_present_for_empty_containers_and_blank():
    assert is_present(None) is False
    assert is_present("") is False
    assert is_present("  ") is False
    assert is_present([]) is False
    assert is_present({}) is False
    assert is_present(0) is True
    assert is_present("left heel") is True
    assert is_present(["cbc"]) is True


def test_lookup_value_vitals_and_visit_paths():
    visit = make_visit(wound_site="left heel", specimens=["cbc"])
    vitals = visit.vitals
    assert lookup_value(visit, vitals, "wound_site") == "left heel"
    assert lookup_value(visit, vitals, "specimens") == ["cbc"]
    assert lookup_value(visit, vitals, "vitals.heart_rate_bpm") == 76


def test_missing_required_injection_without_meds():
    visit = make_visit(medications=[])
    flags = missing_required(visit, visit.vitals)
    assert any(flag.field == "medications" for flag in flags)
    assert all(flag.code == "missing_required" for flag in flags)
    assert all(flag.action == "clinician_review" for flag in flags)


def test_missing_required_wound_site():
    visit = make_visit(
        service="wound_care",
        medications=[],
        wound_site=None,
        vitals=make_vitals(),
    )
    flags = missing_required(visit, visit.vitals)
    assert [flag.field for flag in flags] == ["wound_site"]


def test_missing_required_blood_draw_specimens():
    visit = make_visit(
        service="blood_draw",
        medications=[],
        specimens=[],
        notes="Drew labs. Tubes not listed.",
    )
    flags = missing_required(visit, visit.vitals)
    assert [flag.field for flag in flags] == ["specimens"]


def test_missing_required_infusion_vitals():
    visit = make_visit(
        service="infusion",
        vitals=Vitals(),
        medications=[make_med(name="normal saline", dose="500 mL", route="IV")],
        notes="Started saline. Vitals not written.",
    )
    fields = {flag.field for flag in missing_required(visit, Vitals())}
    assert fields == {
        "vitals.heart_rate_bpm",
        "vitals.systolic_mmhg",
        "vitals.temperature_f",
    }


def test_vitals_service_requires_four_fields():
    visit = make_visit(
        service="vitals",
        medications=[],
        vitals=Vitals(temperature_f=98.6),
        notes="Only a temperature was written.",
    )
    fields = {flag.field for flag in missing_required(visit, visit.vitals)}
    assert "vitals.systolic_mmhg" in fields
    assert "vitals.diastolic_mmhg" in fields
    assert "vitals.heart_rate_bpm" in fields
    assert "vitals.temperature_f" not in fields


def test_skilled_nursing_required_fields():
    visit = make_visit(
        service="skilled_nursing",
        medications=[],
        vitals=Vitals(),
        notes="Home safety check. Vitals not taken.",
    )
    fields = {flag.field for flag in missing_required(visit, Vitals())}
    assert fields == {
        "vitals.temperature_f",
        "vitals.systolic_mmhg",
        "vitals.heart_rate_bpm",
    }


def test_complete_injection_has_no_missing_flags():
    visit = make_visit()
    assert missing_required(visit, visit.vitals) == []


def test_flag_vital_ranges_none_skipped():
    assert flag_vital_ranges(Vitals()) == []


def test_flag_vital_ranges_in_band_inclusive():
    vitals = Vitals(
        temperature_f=96.0,
        systolic_mmhg=90,
        diastolic_mmhg=60,
        heart_rate_bpm=50,
        respiratory_rate=12,
        spo2_percent=92,
        blood_glucose_mgdl=70,
    )
    assert flag_vital_ranges(vitals) == []
    high_edge = Vitals(
        temperature_f=100.4,
        systolic_mmhg=140,
        diastolic_mmhg=90,
        heart_rate_bpm=100,
        respiratory_rate=20,
        spo2_percent=100,
        blood_glucose_mgdl=180,
    )
    assert flag_vital_ranges(high_edge) == []


def test_flag_each_vital_high_and_low():
    highs = {
        "temperature_f": 102.8,
        "systolic_mmhg": 182,
        "diastolic_mmhg": 104,
        "heart_rate_bpm": 130,
        "respiratory_rate": 28,
        "spo2_percent": 101,
        "blood_glucose_mgdl": 240,
    }
    lows = {
        "temperature_f": 94.0,
        "systolic_mmhg": 80,
        "diastolic_mmhg": 50,
        "heart_rate_bpm": 40,
        "respiratory_rate": 8,
        "spo2_percent": 88,
        "blood_glucose_mgdl": 55,
    }
    for name, value in highs.items():
        flags = flag_vital_ranges(Vitals.model_validate({name: value}))
        assert len(flags) == 1
        assert flags[0].code == "out_of_range"
        assert flags[0].field == name
        assert "Not a diagnosis" in flags[0].message
    for name, value in lows.items():
        flags = flag_vital_ranges(Vitals.model_validate({name: value}))
        assert flags[0].field == name
        assert flags[0].code == "out_of_range"


def test_custom_bands_from_fixture():
    raw = json.loads((FIXTURES / "bands_tight.json").read_text())
    bands = {key: tuple(value) for key, value in raw.items()}
    vitals = Vitals(systolic_mmhg=122, heart_rate_bpm=76)
    flags = flag_vital_ranges(vitals, bands=bands)
    fields = {flag.field for flag in flags}
    assert fields == {"systolic_mmhg"}
    # 76 is inside the tight HR band 60-80
    assert "heart_rate_bpm" not in fields


def test_extra_band_key_does_not_break_known_fields():
    flags = flag_vital_ranges(
        Vitals(heart_rate_bpm=76),
        bands={"not_a_vital": (0.0, 1.0)},
    )
    assert flags == []


def test_structure_visit_parses_notes_when_structured_vitals_missing():
    visit = make_visit(
        service="skilled_nursing",
        medications=[],
        vitals=None,
        notes="BP 128/76, HR 72, temp 98.6 F. Home safety reviewed.",
    )
    result = structure_visit(visit)
    assert result.vitals.systolic_mmhg == 128
    assert result.vitals.heart_rate_bpm == 72
    assert result.vitals.temperature_f == 98.6
    assert "systolic_mmhg" in result.filled_from_notes
    assert result.flags == []


def test_structure_visit_flags_missing_and_range():
    visit = make_visit(
        service="wound_care",
        medications=[],
        wound_site=None,
        vitals=Vitals(temperature_f=102.4, heart_rate_bpm=80, systolic_mmhg=118),
        notes="Dressing change. Site not written.",
    )
    result = structure_visit(visit)
    codes = {flag.code for flag in result.flags}
    fields = {flag.field for flag in result.flags}
    assert "missing_required" in codes
    assert "out_of_range" in codes
    assert "wound_site" in fields
    assert "temperature_f" in fields


def test_structure_visit_custom_bands():
    visit = make_visit(vitals=make_vitals(systolic_mmhg=130))
    result = structure_visit(visit, bands={"systolic_mmhg": (90.0, 125.0)})
    assert any(flag.field == "systolic_mmhg" for flag in result.flags)


def test_sample_injection_is_clean():
    visit = Visit.model_validate_json(
        (SAMPLES / "visit_injection.json").read_text(encoding="utf-8")
    )
    result = structure_visit(visit)
    assert result.flags == []
    assert result.vitals.heart_rate_bpm == 76


def test_sample_wound_missing_site():
    visit = Visit.model_validate_json(
        (SAMPLES / "visit_wound_missing.json").read_text(encoding="utf-8")
    )
    result = structure_visit(visit)
    assert any(
        flag.code == "missing_required" and flag.field == "wound_site"
        for flag in result.flags
    )


def test_sample_high_bp_flagged():
    visit = Visit.model_validate_json(
        (SAMPLES / "visit_vitals_high.json").read_text(encoding="utf-8")
    )
    result = structure_visit(visit)
    fields = {flag.field for flag in result.flags if flag.code == "out_of_range"}
    assert "systolic_mmhg" in fields
    assert "diastolic_mmhg" in fields


def test_sample_notes_parse_fills_required_vitals():
    visit = Visit.model_validate_json(
        (SAMPLES / "visit_notes_parse.json").read_text(encoding="utf-8")
    )
    result = structure_visit(visit)
    assert result.flags == []
    assert result.filled_from_notes
    assert result.vitals.systolic_mmhg == 128


def test_default_bands_cover_every_vital_field():
    assert set(DEFAULT_VITAL_BANDS) == set(VITAL_FIELD_NAMES)


def test_format_line_partial_bp():
    assert Vitals(systolic_mmhg=120).format_line() == "systolic 120 mmHg"
    assert Vitals(diastolic_mmhg=80).format_line() == "diastolic 80 mmHg"
    assert Vitals().format_line() == "not recorded"
    assert "glucose 110 mg/dL" in Vitals(blood_glucose_mgdl=110).format_line()
    assert "RR 16" in Vitals(respiratory_rate=16).format_line()
