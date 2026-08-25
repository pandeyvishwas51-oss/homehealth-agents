"""Stress, boundary, unicode, and malformed-input cases."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from carenote.agent import (
    _merge_follow_up,
    _message_content,
    contains_forbidden_clinical,
    draft,
    extract_json_object,
    run,
)
from carenote.cli import load_json, load_visit, main
from carenote.models import (
    FollowUp,
    MedicationGiven,
    Visit,
    Vitals,
    required_fields_for,
    service_label,
)
from carenote.structure import (
    _as_float,
    _as_int,
    celsius_to_fahrenheit,
    flag_vital_ranges,
    is_present,
    lookup_value,
    parse_vitals_from_notes,
    structure_visit,
)

from tests.conftest import SAMPLES, make_med, make_visit, make_vitals


def test_parse_none_and_empty_notes_are_blank_vitals():
    assert parse_vitals_from_notes(None).recorded_fields() == []
    assert parse_vitals_from_notes("").recorded_fields() == []


def test_parse_rejects_wrong_types():
    with pytest.raises(TypeError, match="notes must be a string"):
        parse_vitals_from_notes(12345)
    with pytest.raises(TypeError, match="notes must be a string"):
        parse_vitals_from_notes(b"BP 120/80")
    with pytest.raises(TypeError, match="notes must be a string"):
        parse_vitals_from_notes(["BP 120/80"])


def test_parse_unicode_emoji_and_control_characters():
    notes = "Visit ok \u2603 \U0001f9d1\u200d\u2695\ufe0f. BP 118/76, HR 72, temp 98.6 F.\n\t"
    vitals = parse_vitals_from_notes(notes)
    assert vitals.systolic_mmhg == 118
    assert vitals.diastolic_mmhg == 76
    assert vitals.heart_rate_bpm == 72
    assert vitals.temperature_f == 98.6

    messy = "BP 121/81\x00\x07 HR 64 temp 99.1 F \x1b[31m"
    vitals = parse_vitals_from_notes(messy)
    assert vitals.systolic_mmhg == 121
    assert vitals.heart_rate_bpm == 64
    assert vitals.temperature_f == 99.1


def test_parse_arabic_and_fullwidth_digits_are_ignored():
    # ASCII-only tokens. Unicode numerals must not crash and must not be read
    # as Western vitals (int() rejects them on Python 3.11-3.13).
    arabic = parse_vitals_from_notes("BP ١٢٢/٨٠ HR ٧٦")
    assert arabic.recorded_fields() == []
    fullwidth = parse_vitals_from_notes("BP １２２/８０")
    assert fullwidth.recorded_fields() == []


def test_parse_mixed_scripts_still_finds_ascii_tokens():
    notes = "备注 BP 130/85 心率 HR 88 temp 98.2 F fin"
    vitals = parse_vitals_from_notes(notes)
    assert vitals.systolic_mmhg == 130
    assert vitals.heart_rate_bpm == 88
    assert vitals.temperature_f == 98.2


def test_parse_does_not_hang_on_long_whitespace_gaps():
    notes = "blood" + (" " * 20000) + "pressure 119/77 HR" + (" " * 20000) + "66"
    start = time.monotonic()
    vitals = parse_vitals_from_notes(notes)
    elapsed = time.monotonic() - start
    assert elapsed < 2.0
    assert vitals.systolic_mmhg == 119
    assert vitals.heart_rate_bpm == 66


def test_parse_very_long_notes_last_match_wins():
    junk = ("no vitals here. " * 4000) + "Yesterday BP 190/110. "
    notes = junk + "Today BP 122/80, HR 76, temp 98.6 F, SpO2 97%, RR 16, glucose 110."
    start = time.monotonic()
    vitals = parse_vitals_from_notes(notes)
    elapsed = time.monotonic() - start
    assert elapsed < 2.0
    assert vitals.systolic_mmhg == 122
    assert vitals.diastolic_mmhg == 80
    assert vitals.heart_rate_bpm == 76
    assert vitals.temperature_f == 98.6
    assert vitals.spo2_percent == 97.0
    assert vitals.respiratory_rate == 16
    assert vitals.blood_glucose_mgdl == 110.0


def test_celsius_rejects_non_numeric_and_nonfinite():
    with pytest.raises(TypeError, match="celsius must be a number"):
        celsius_to_fahrenheit("37")
    with pytest.raises(TypeError, match="celsius must be a number"):
        celsius_to_fahrenheit(True)
    with pytest.raises(ValueError, match="finite"):
        celsius_to_fahrenheit(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        celsius_to_fahrenheit(float("inf"))
    assert celsius_to_fahrenheit(0) == 32.0
    assert celsius_to_fahrenheit(-40) == -40.0


def test_lookup_value_unknown_paths_are_clear_errors():
    visit = make_visit()
    with pytest.raises(ValueError, match="invalid field path"):
        lookup_value(visit, visit.vitals, "")
    with pytest.raises(ValueError, match="unknown vitals field"):
        lookup_value(visit, visit.vitals, "vitals.")
    with pytest.raises(ValueError, match="unknown vitals field"):
        lookup_value(visit, visit.vitals, "vitals.nope")
    with pytest.raises(ValueError, match="unknown field path"):
        lookup_value(visit, visit.vitals, "not_a_field")


def test_required_fields_unknown_service_is_value_error():
    with pytest.raises(ValueError, match="unknown service"):
        required_fields_for("massage")
    with pytest.raises(ValueError, match="unknown service"):
        required_fields_for("")
    assert service_label("") == ""


def test_is_present_treats_blank_list_items_as_missing():
    assert is_present([""]) is False
    assert is_present(["  ", None]) is False
    assert is_present(["cbc", ""]) is True
    assert is_present([0]) is True


def test_blank_specimens_do_not_satisfy_blood_draw():
    visit = make_visit(
        service="blood_draw",
        medications=[],
        specimens=["", "   "],
        notes="Drew labs. Tube labels blank.",
    )
    assert visit.specimens == []
    result = structure_visit(visit)
    assert any(flag.field == "specimens" for flag in result.flags)


def test_flag_ranges_reject_malformed_bands():
    vitals = Vitals(heart_rate_bpm=76)
    with pytest.raises(ValueError, match="\\(low, high\\) pair"):
        flag_vital_ranges(vitals, bands={"heart_rate_bpm": (50.0,)})
    with pytest.raises(ValueError, match="\\(low, high\\) pair"):
        flag_vital_ranges(vitals, bands={"heart_rate_bpm": None})
    with pytest.raises(ValueError, match="numeric"):
        flag_vital_ranges(vitals, bands={"heart_rate_bpm": ("low", "high")})
    with pytest.raises(ValueError, match="\\(low, high\\) pair"):
        flag_vital_ranges(vitals, bands={"heart_rate_bpm": 50})
    with pytest.raises(ValueError, match="greater than high"):
        flag_vital_ranges(vitals, bands={"heart_rate_bpm": (100.0, 50.0)})
    with pytest.raises(ValueError, match="finite"):
        flag_vital_ranges(
            vitals, bands={"heart_rate_bpm": (float("nan"), 100.0)}
        )
    with pytest.raises(ValueError, match="boolean"):
        flag_vital_ranges(vitals, bands={"heart_rate_bpm": (True, 100)})
    with pytest.raises(TypeError, match="mapping"):
        flag_vital_ranges(vitals, bands=[(50.0, 100.0)])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Vitals"):
        flag_vital_ranges("nope")  # type: ignore[arg-type]


def test_structure_visit_rejects_non_visit_and_bad_bands():
    with pytest.raises(TypeError, match="Visit"):
        structure_visit({"id": "vis-x"})  # type: ignore[arg-type]
    visit = make_visit()
    with pytest.raises(ValueError, match="greater than high"):
        structure_visit(visit, bands={"systolic_mmhg": (140.0, 90.0)})


def test_vitals_reject_nan_inf_and_bool():
    with pytest.raises(ValidationError, match="finite"):
        Vitals(temperature_f=float("nan"))
    with pytest.raises(ValidationError, match="finite"):
        Vitals(temperature_f=float("inf"))
    with pytest.raises(ValidationError, match="finite"):
        Vitals(spo2_percent=float("-inf"))
    with pytest.raises(ValidationError, match="boolean"):
        Vitals(heart_rate_bpm=True)
    with pytest.raises(ValidationError, match="boolean"):
        Vitals(temperature_f=False)
    with pytest.raises(ValidationError, match="finite"):
        Vitals(temperature_f="NaN")
    with pytest.raises(ValidationError, match="finite"):
        Vitals(blood_glucose_mgdl="inf")


def test_vitals_boundary_and_extreme_numbers():
    assert Vitals(heart_rate_bpm=0).heart_rate_bpm == 0
    assert Vitals(systolic_mmhg=-1).systolic_mmhg == -1
    huge = Vitals(heart_rate_bpm=10**9)
    flags = flag_vital_ranges(huge)
    assert flags[0].code == "out_of_range"
    assert Vitals(temperature_f=0.0).temperature_f == 0.0
    flags = flag_vital_ranges(Vitals(temperature_f=0.0))
    assert flags[0].field == "temperature_f"


def test_visit_rejects_blank_identity_and_prefix_only_patient():
    with pytest.raises(ValidationError, match="blank"):
        make_visit(id="   ")
    with pytest.raises(ValidationError, match="blank"):
        make_visit(provider_role="\t")
    with pytest.raises(ValidationError, match="label after"):
        make_visit(patient_ref="Patient-")
    with pytest.raises(ValidationError, match="label after"):
        make_visit(patient_ref="Patient-   ")


def test_medication_rejects_blank_name_and_dose():
    with pytest.raises(ValidationError, match="blank"):
        MedicationGiven(name="   ", dose="1 mg")
    with pytest.raises(ValidationError, match="blank"):
        MedicationGiven(name="saline", dose="  ")
    med = MedicationGiven(name="saline", dose="500 mL", route="  ", site="  ")
    assert med.route == "unspecified"
    assert med.site is None


def test_follow_up_drops_blank_and_non_string_items():
    follow = FollowUp(needed=True, items=["", "  ", "Call clinic", 12])  # type: ignore[list-item]
    assert follow.items == ["Call clinic"]
    assert follow.needed is True
    empty = FollowUp(needed=True, items=["  "])
    assert empty.items == []
    assert empty.needed is False


def test_follow_up_hint_whitespace_becomes_none():
    visit = make_visit(follow_up_hint="   ")
    assert visit.follow_up_hint is None
    result = structure_visit(visit)
    assert result.visit.follow_up_hint is None


def test_datetime_min_max_and_aware():
    low = make_visit(visit_at=datetime.min)
    high = make_visit(visit_at=datetime.max)
    aware = make_visit(visit_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert "0001-01-01" in structure_visit(low).visit.visit_at.strftime(
        "%Y-%m-%d"
    )
    text = high.visit_at.strftime("%Y-%m-%d %H:%M")
    assert "9999-12-31" in text
    assert aware.visit_at.tzinfo is timezone.utc


def test_extract_json_object_malformed_and_wrong_types():
    with pytest.raises(TypeError, match="text must be a string"):
        extract_json_object(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a string"):
        extract_json_object({"a": 1})  # type: ignore[arg-type]
    assert extract_json_object("") is None
    assert extract_json_object("{") is None
    assert extract_json_object('{"a": 1') is None
    assert extract_json_object('{"a": 1,}') is None
    assert extract_json_object("[]") is None
    assert extract_json_object("null") is None
    assert extract_json_object("true") is None
    assert extract_json_object('{"a": 1, "a": 2}') == {"a": 2}
    nested = extract_json_object('{"outer": {"inner": [1, 2]}}')
    assert nested == {"outer": {"inner": [1, 2]}}


def test_extract_json_object_huge_and_unicode():
    payload = {"notes": "就诊 " + ("x" * 20000) + " \U0001f4a9"}
    text = json.dumps(payload, ensure_ascii=False)
    assert extract_json_object(text) == payload
    fenced = "```json\n" + text + "\n```"
    assert extract_json_object(fenced) == payload


def test_contains_forbidden_clinical_types_and_unicode():
    with pytest.raises(TypeError, match="text must be a string"):
        contains_forbidden_clinical(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="text must be a string"):
        contains_forbidden_clinical(b"diagnosis")  # type: ignore[arg-type]
    assert contains_forbidden_clinical("") is False
    assert contains_forbidden_clinical("诊断 diagnosis 😊") is True
    assert contains_forbidden_clinical("site clean \U0001f49a") is False


def test_merge_follow_up_skips_none_and_non_strings():
    structured = structure_visit(make_visit())
    follow = _merge_follow_up(structured, [None, 12, "  ", "Call clinic"], "llm")
    assert follow.items == ["Call clinic"]
    follow = _merge_follow_up(structured, None, "llm")  # type: ignore[arg-type]
    assert follow.items == []


def test_message_content_partial_and_empty_shapes():
    assert _message_content(None) == (None, "empty", None)
    assert _message_content(SimpleNamespace())[0] is None
    truncated = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content='{"what_was_done": "half', refusal=None),
            )
        ]
    )
    text, reason, refusal = _message_content(truncated)
    assert text.startswith('{"what_was_done"')
    assert reason == "length"
    assert refusal is None


def test_run_rejects_non_visit():
    with pytest.raises(TypeError, match="Visit"):
        run({"id": "vis-x"}, use_llm=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="StructuredVisit"):
        draft({"visit": "nope"}, use_llm=False)  # type: ignore[arg-type]


def test_as_int_and_as_float_unparseable():
    assert _as_int(None) is None
    assert _as_int("abc") is None
    assert _as_float(None) is None
    assert _as_float("abc") is None
    assert _as_float("inf") is None
    assert _as_float("nan") is None
    assert _as_int("76") == 76
    assert _as_float("98.6") == 98.6


def test_specimens_and_follow_up_wrong_shapes():
    with pytest.raises(ValidationError, match="list"):
        make_visit(specimens="cbc")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="strings"):
        make_visit(specimens=[1])  # type: ignore[arg-type]
    visit = make_visit(specimens=None)
    assert visit.specimens == []
    with pytest.raises(ValidationError, match="list"):
        FollowUp(items="call clinic")  # type: ignore[arg-type]
    follow = FollowUp(items=None)  # type: ignore[arg-type]
    assert follow.items == []
    assert follow.needed is False
    med = MedicationGiven(name="saline", dose="500 mL", site=None, time=None)
    assert med.site is None
    assert med.time is None
    assert Vitals.finite_floats(None) is None
    with pytest.raises(ValueError, match="finite"):
        Vitals.finite_floats(float("nan"))


def test_run_unicode_notes_and_large_lists(tmp_path):
    meds = [make_med(name=f"med-{i}", dose=f"{i} mg") for i in range(400)]
    specimens = [f"tube-{i}" for i in range(800)]
    visit = make_visit(
        service="blood_draw",
        notes="Labs drawn. 就诊完成 \U0001f9ec BP 118/76 HR 70 temp 98.2 F.",
        medications=meds,
        specimens=specimens,
        vitals=None,
    )
    start = time.monotonic()
    record = run(visit, use_llm=False, audit_path=tmp_path / "a.jsonl")
    elapsed = time.monotonic() - start
    assert elapsed < 5.0
    assert record.status == "unsigned"
    assert len(record.medications) == 400
    assert len(record.specimens) == 800
    assert record.vitals.systolic_mmhg == 118
    payload = json.loads((tmp_path / "a.jsonl").read_text(encoding="utf-8"))
    assert "就诊完成" in payload["inputs"]["notes"]


def test_run_min_max_dates(tmp_path):
    record = run(
        make_visit(visit_at=datetime.min),
        use_llm=False,
        audit_path=tmp_path / "a.jsonl",
    )
    assert "0001-01-01" in record.to_summary()
    record = run(
        make_visit(visit_at=datetime.max),
        use_llm=False,
        audit_path=tmp_path / "b.jsonl",
    )
    assert "9999-12-31" in record.to_summary()


def test_cli_malformed_json_files(tmp_path, capsys):
    truncated = tmp_path / "trunc.json"
    truncated.write_text('{"id": "vis-x", "patient_ref":')
    assert main(["draft", str(truncated), "--no-llm"]) == 1
    assert "error:" in capsys.readouterr().err

    empty = tmp_path / "empty.json"
    empty.write_text("")
    assert main(["draft", str(empty), "--no-llm"]) == 1

    scalar = tmp_path / "null.json"
    scalar.write_text("null")
    assert main(["draft", str(scalar), "--no-llm"]) == 1

    wrapped_bad = tmp_path / "wrap.json"
    wrapped_bad.write_text(json.dumps({"visit": "not-an-object"}))
    assert main(["draft", str(wrapped_bad), "--no-llm"]) == 1

    listed = tmp_path / "list.json"
    listed.write_text("[]")
    with pytest.raises(ValueError, match="JSON object"):
        load_visit(listed)


def test_cli_extra_and_missing_fields(tmp_path, capsys):
    extra = tmp_path / "extra.json"
    extra.write_text(
        json.dumps(
            {
                "id": "vis-x",
                "patient_ref": "Patient-Z00",
                "service": "injection",
                "provider_role": "RN",
                "notes": "ok",
                "mystery": 1,
            }
        )
    )
    assert main(["draft", str(extra), "--no-llm"]) == 1
    assert "error:" in capsys.readouterr().err

    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"id": "vis-x", "notes": "ok"}))
    assert main(["draft", str(missing), "--no-llm"]) == 1


def test_cli_duplicate_keys_last_wins(tmp_path, capsys):
    path = tmp_path / "dup.json"
    path.write_text(
        '{"id": "first", "id": "vis-dup", "patient_ref": "Patient-Z00",'
        ' "service": "injection", "provider_role": "RN",'
        ' "notes": "Gave insulin as ordered. Site clean.",'
        ' "medications": [{"name": "insulin lispro", "dose": "4 units"}],'
        ' "vitals": {"heart_rate_bpm": 76, "systolic_mmhg": 122}}'
    )
    code = main(
        ["draft", str(path), "--no-llm", "--json", "--audit", str(tmp_path / "a.jsonl")]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["visit_id"] == "vis-dup"


def test_cli_utf8_bom_and_invalid_bytes(tmp_path, capsys):
    inner = json.loads((SAMPLES / "visit_injection.json").read_text())
    bom = tmp_path / "bom.json"
    bom.write_bytes(b"\xef\xbb\xbf" + json.dumps(inner).encode("utf-8"))
    code = main(
        [
            "draft",
            str(bom),
            "--no-llm",
            "--json",
            "--audit",
            str(tmp_path / "a.jsonl"),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["visit_id"] == "vis-inject-001"

    bad = tmp_path / "latin.json"
    bad.write_bytes(b'{"id": "\xff"}')
    assert main(["draft", str(bad), "--no-llm"]) == 1
    assert "error:" in capsys.readouterr().err


def test_load_json_allows_list_but_not_scalar(tmp_path):
    listed = tmp_path / "arr.json"
    listed.write_text("[1, 2]")
    assert load_json(listed) == [1, 2]
    scalar = tmp_path / "num.json"
    scalar.write_text("0")
    with pytest.raises(ValueError, match="JSON object or list"):
        load_json(scalar)


def test_visit_wrong_types_and_extra_nested_fields():
    with pytest.raises(ValidationError):
        Visit.model_validate(
            {
                "id": "vis-x",
                "patient_ref": "Patient-Z00",
                "service": "injection",
                "provider_role": "RN",
                "notes": "ok",
                "vitals": {"heart_rate_bpm": "fast"},
            }
        )
    with pytest.raises(ValidationError):
        Visit.model_validate(
            {
                "id": "vis-x",
                "patient_ref": "Patient-Z00",
                "service": "injection",
                "provider_role": "RN",
                "notes": "ok",
                "vitals": {"mystery": 1},
            }
        )
    with pytest.raises(ValidationError):
        make_visit(medications="insulin")  # type: ignore[arg-type]


def test_negative_and_zero_parsed_vitals_flagged():
    visit = make_visit(
        vitals=Vitals(
            temperature_f=0.0,
            systolic_mmhg=0,
            heart_rate_bpm=0,
        ),
        notes="Placeholder zeros written in structured fields.",
    )
    result = structure_visit(visit)
    fields = {flag.field for flag in result.flags if flag.code == "out_of_range"}
    assert "systolic_mmhg" in fields
    assert "heart_rate_bpm" in fields
    assert "temperature_f" in fields
    parsed = parse_vitals_from_notes("BP 80/40 HR 40 temp 90.0 F.")
    assert parsed.systolic_mmhg == 80
    assert parsed.heart_rate_bpm == 40
    flags = {flag.field for flag in flag_vital_ranges(parsed)}
    assert "systolic_mmhg" in flags
    assert "heart_rate_bpm" in flags
    assert "temperature_f" in flags
