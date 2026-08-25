"""Edge cases for intake, loaders, and matching. No network."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from dispatch.cli import load_json, load_providers, load_request, main
from dispatch.matching import (
    availability_score,
    credential_valid_on,
    load_score,
    match_request,
    merge_intervals,
    proximity_score,
    requirements_for,
    score_provider,
    score_weights,
    services_covered_by,
)
from dispatch.models import (
    KNOWN_SERVICES,
    Credential,
    DispatchPlan,
    Priority,
    Provider,
    TimeWindow,
    VisitRequest,
    as_naive_utc,
    format_plan,
)
from tests.conftest import cred, make_provider, make_request, window


def test_empty_ids_and_names_rejected():
    with pytest.raises(ValidationError):
        make_provider(id="")
    with pytest.raises(ValidationError):
        make_provider(name="")
    with pytest.raises(ValidationError):
        make_provider(home_area="")
    with pytest.raises(ValidationError):
        make_request(id="")
    with pytest.raises(ValidationError):
        make_request(patient_label="")
    with pytest.raises(ValidationError):
        make_request(area="")
    with pytest.raises(ValidationError):
        cred("", "2027-01-01")


def test_missing_required_fields():
    with pytest.raises(ValidationError):
        VisitRequest.model_validate({"patient_label": "P"})
    with pytest.raises(ValidationError):
        Provider.model_validate({"id": "p1", "name": "N"})
    with pytest.raises(ValidationError):
        TimeWindow.model_validate({"start": "2026-08-24T09:00:00"})
    with pytest.raises(ValidationError):
        Credential.model_validate({"kind": "rn_license"})


def test_none_and_wrong_types_on_visit():
    with pytest.raises(ValidationError):
        make_request(services=None)
    with pytest.raises(ValidationError):
        make_request(duration_minutes=None)
    with pytest.raises(ValidationError):
        make_request(duration_minutes="forty-five")
    with pytest.raises(ValidationError):
        make_request(priority="critical")
    with pytest.raises(ValidationError):
        make_request(window="morning")
    with pytest.raises(ValidationError):
        make_request(services="injection")
    with pytest.raises(ValidationError):
        make_provider(current_load="busy")
    with pytest.raises(ValidationError):
        make_provider(skills="nursing")
    with pytest.raises(ValidationError):
        make_provider(availability=None)


def test_extra_fields_forbidden():
    payload = make_request().model_dump(mode="json")
    payload["surprise"] = 1
    with pytest.raises(ValidationError):
        VisitRequest.model_validate(payload)
    row = make_provider().model_dump(mode="json")
    row["pager"] = "555"
    with pytest.raises(ValidationError):
        Provider.model_validate(row)
    with pytest.raises(ValidationError):
        TimeWindow.model_validate(
            {
                "start": "2026-08-24T09:00:00",
                "end": "2026-08-24T12:00:00",
                "tz": "UTC",
            }
        )


def test_duration_boundaries():
    with pytest.raises(ValidationError):
        make_request(duration_minutes=0)
    with pytest.raises(ValidationError):
        make_request(duration_minutes=-5)
    with pytest.raises(ValidationError):
        make_provider(current_load=-1)
    exact = make_request(duration_minutes=180, window=window(9, 0, 12, 0))
    assert exact.duration_minutes == 180
    with pytest.raises(ValidationError):
        make_request(duration_minutes=181, window=window(9, 0, 12, 0))


def test_load_and_proximity_reject_bad_numbers():
    with pytest.raises(ValueError):
        proximity_score(float("nan"))
    with pytest.raises(ValueError):
        proximity_score(float("inf"))
    with pytest.raises(ValueError):
        proximity_score(float("-inf"))
    with pytest.raises(ValueError):
        proximity_score("10")
    with pytest.raises(ValueError):
        proximity_score(None)
    with pytest.raises(ValueError):
        load_score(None)
    with pytest.raises(ValueError):
        load_score(True)
    with pytest.raises(ValueError):
        load_score(1.5)
    with pytest.raises(ValueError):
        availability_score(float("nan"), 60, 45)
    with pytest.raises(ValueError):
        availability_score("x", 60, 45)


def test_score_weights_string_stat_matches_enum():
    assert score_weights("stat") == score_weights(Priority.STAT)
    assert score_weights("urgent") == score_weights(Priority.URGENT)
    assert score_weights("routine") == score_weights(Priority.ROUTINE)
    with pytest.raises(ValueError, match="unknown priority"):
        score_weights("critical")
    with pytest.raises(ValueError, match="unknown priority"):
        score_weights(None)


def test_requirements_for_unknown_and_none():
    with pytest.raises(ValueError, match="unknown services"):
        requirements_for(["massage"])
    with pytest.raises(ValueError, match="required"):
        requirements_for(None)
    skills, credentials = requirements_for([])
    assert skills == ()
    assert credentials == ()
    skills, credentials = requirements_for(["injection", "injection"])
    assert skills == ("nursing",)
    assert "rn_license" in credentials


def test_services_covered_by_unknown_raises():
    with pytest.raises(ValueError, match="unknown services"):
        services_covered_by(make_provider(), ["telepathy"], date(2026, 8, 24))


def test_match_request_rejects_none_and_wrong_types():
    with pytest.raises(TypeError, match="request"):
        match_request(None, [])
    with pytest.raises(TypeError, match="VisitRequest"):
        match_request({"id": "x"}, [make_provider()])
    with pytest.raises(TypeError, match="providers"):
        match_request(make_request(), None)
    with pytest.raises(TypeError, match="providers"):
        match_request(make_request(), "prov-test")
    with pytest.raises(TypeError, match="providers"):
        match_request(make_request(), 123)
    with pytest.raises(TypeError, match="providers"):
        match_request(make_request(), [make_provider().model_dump()])


def test_iso_z_request_matches_naive_provider():
    request = VisitRequest.model_validate(
        {
            "id": "vis-z",
            "patient_label": "Patient-Z",
            "area": "999001",
            "services": ["injection"],
            "window": {
                "start": "2026-08-24T09:00:00Z",
                "end": "2026-08-24T12:00:00Z",
            },
        }
    )
    assert request.window.start.tzinfo is None
    result = match_request(request, [make_provider()])
    assert result.recommended is not None
    assert result.recommended.members[0].provider_id == "prov-test"


def test_mixed_offset_window_normalizes_to_utc_naive():
    tw = TimeWindow(
        start=datetime(2026, 8, 24, 14, 30, tzinfo=timezone.utc),
        end=datetime(2026, 8, 24, 16, 30, tzinfo=timezone.utc),
    )
    assert tw.start == datetime(2026, 8, 24, 14, 30)
    assert tw.start.tzinfo is None
    shifted = TimeWindow(
        start=datetime(2026, 8, 24, 9, 0, tzinfo=timezone.utc),
        end=datetime(2026, 8, 24, 12, 0, tzinfo=timezone.utc),
    )
    naive_provider = make_provider()
    request = make_request(window=shifted)
    result = match_request(request, [naive_provider])
    assert result.recommended is not None


def test_as_naive_utc_leaves_naive_alone():
    moment = datetime(2026, 8, 24, 9, 0)
    assert as_naive_utc(moment) is moment


def test_aware_end_before_start_after_utc_convert_rejected():
    with pytest.raises(ValidationError):
        TimeWindow(
            start=datetime(2026, 8, 24, 12, 0, tzinfo=timezone.utc),
            end=datetime(2026, 8, 24, 12, 0, tzinfo=timezone.utc),
        )


def test_unicode_emoji_and_control_chars_round_trip():
    request = make_request(
        patient_label="患者-日本語 😀",
        special_instructions="café naïve\nline2\tbell\x07",
    )
    provider = make_provider(name="José García 🩺", notes="n\x00ll")
    result = match_request(request, [provider])
    assert result.recommended is not None
    text = format_plan(
        DispatchPlan(
            request_id=request.id,
            recommended=result.recommended.members,
            recommended_score=result.recommended.score,
            explanation="ok",
            explanation_source="rules",
            special_instructions=request.special_instructions,
        )
    )
    assert "José García" in text
    assert "café naïve" in text
    assert "患者-日本語" == request.patient_label.split(" ")[0]


def test_credential_date_min_and_max():
    ancient = make_provider(credentials=[Credential(kind="rn_license", expires_on=date.min)])
    forever = make_provider(
        id="prov-forever",
        credentials=[Credential(kind="rn_license", expires_on=date.max)],
    )
    request = make_request()
    assert score_provider(request, ancient).eligible is False
    assert score_provider(request, forever).eligible is True
    with pytest.raises(ValueError, match="on_date"):
        credential_valid_on(forever.credentials, "rn_license", None)
    with pytest.raises(ValueError, match="credentials"):
        credential_valid_on(None, "rn_license", date(2026, 8, 24))


def test_merge_intervals_none_raises():
    with pytest.raises(ValueError, match="windows"):
        merge_intervals(None)


def test_window_one_second_still_valid():
    tw = TimeWindow(
        start=datetime(2026, 8, 24, 9, 0, 0),
        end=datetime(2026, 8, 24, 9, 0, 1),
    )
    assert tw.minutes() == pytest.approx(1 / 60)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_json_malformed_and_empty(tmp_path):
    truncated = _write(tmp_path / "trunc.json", '{"id": "x",')
    with pytest.raises(ValueError, match="malformed JSON"):
        load_json(truncated)
    empty = _write(tmp_path / "empty.json", "")
    with pytest.raises(ValueError, match="malformed JSON"):
        load_json(empty)
    trailing = _write(tmp_path / "comma.json", '{"a": 1,}')
    with pytest.raises(ValueError, match="malformed JSON"):
        load_json(trailing)
    lone = _write(tmp_path / "str.json", '"hello"')
    with pytest.raises(ValueError, match="JSON object or list"):
        load_json(lone)


def test_load_json_duplicate_keys(tmp_path):
    path = _write(
        tmp_path / "dup.json",
        '{"id": "first", "id": "second", "patient_label": "P",'
        ' "area": "999001", "services": ["injection"],'
        ' "window": {"start": "2026-08-24T09:00:00",'
        ' "end": "2026-08-24T12:00:00"}}',
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_json(path)


def test_load_json_nested_duplicate_window_key(tmp_path):
    path = _write(
        tmp_path / "dupwin.json",
        '{"id": "v", "patient_label": "P", "area": "999001",'
        ' "services": ["injection"], "window":'
        ' {"start": "2026-08-24T09:00:00", "start": "2026-08-24T10:00:00",'
        ' "end": "2026-08-24T12:00:00"}}',
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_request(path)


def test_load_json_utf8_bom_and_bad_bytes(tmp_path):
    body = {
        "id": "vis-bom",
        "patient_label": "Patient-BOM",
        "area": "999001",
        "services": ["injection"],
        "window": {
            "start": "2026-08-24T09:00:00",
            "end": "2026-08-24T12:00:00",
        },
    }
    bom = tmp_path / "bom.json"
    bom.write_bytes(b"\xef\xbb\xbf" + json.dumps(body).encode("utf-8"))
    assert load_request(bom).id == "vis-bom"
    junk = tmp_path / "latin.json"
    junk.write_bytes(b"\xff\xfe{'not': 'utf8'}")
    with pytest.raises(ValueError, match="UTF-8"):
        load_json(junk)


def test_load_request_wrong_shapes(tmp_path):
    listed = _write(tmp_path / "arr.json", "[]")
    with pytest.raises(ValueError, match="JSON object"):
        load_request(listed)
    wrapped_list = _write(tmp_path / "wrap.json", '{"request": []}')
    with pytest.raises(ValueError, match="JSON object"):
        load_request(wrapped_list)
    wrapped_str = _write(tmp_path / "wraps.json", '{"request": "nope"}')
    with pytest.raises(ValueError, match="JSON object"):
        load_request(wrapped_str)


def test_load_providers_wrong_shapes(tmp_path):
    with pytest.raises(ValueError, match="JSON list"):
        load_providers(_write(tmp_path / "null.json", '{"providers": null}'))
    with pytest.raises(ValueError, match="JSON list"):
        load_providers(_write(tmp_path / "obj.json", '{"providers": {"id": "x"}}'))
    with pytest.raises(ValueError, match="JSON list"):
        load_providers(_write(tmp_path / "str.json", '{"providers": "oops"}'))
    with pytest.raises(ValueError, match="providers"):
        load_providers(_write(tmp_path / "emptyobj.json", "{}"))
    with pytest.raises(ValidationError):
        load_providers(_write(tmp_path / "mixed.json", "[1, 2]"))


def test_cli_reports_malformed_json(tmp_path, capsys):
    bad = _write(tmp_path / "bad.json", "{not json")
    code = main(["plan", str(bad), "--providers", str(tmp_path / "missing.json")])
    assert code == 1
    assert "error:" in capsys.readouterr().err


def test_cli_duplicate_key_exit(tmp_path, capsys):
    request = _write(
        tmp_path / "dup.json",
        '{"id": "a", "id": "b", "patient_label": "P", "area": "999001",'
        ' "services": ["injection"], "window": {"start": "2026-08-24T09:00:00",'
        ' "end": "2026-08-24T12:00:00"}}',
    )
    providers = _write(tmp_path / "providers.json", '{"providers": []}')
    code = main(["plan", str(request), "--providers", str(providers), "--no-llm"])
    assert code == 1
    assert "duplicate JSON key" in capsys.readouterr().err


def test_known_services_frozen():
    assert "injection" in KNOWN_SERVICES
    with pytest.raises(AttributeError):
        KNOWN_SERVICES.add("massage")  # type: ignore[attr-defined]


def test_score_provider_unknown_service_raises():
    with pytest.raises(ValueError, match="unknown services"):
        score_provider(make_request(), make_provider(), services=["massage"])


def test_minimal_cover_rejects_redundant_and_incomplete():
    from dispatch.matching import _is_minimal_cover

    on_date = date(2026, 8, 24)
    nurse = make_provider(id="n")
    tech = make_provider(
        id="x", skills=["xray"], credentials=[cred("xray_license")]
    )
    solo = make_provider(
        id="s",
        skills=["nursing", "xray"],
        credentials=[cred("rn_license"), cred("xray_license")],
    )
    services = ["injection", "x-ray"]
    assert _is_minimal_cover((solo,), services, on_date) is True
    assert _is_minimal_cover((nurse, tech), services, on_date) is True
    assert _is_minimal_cover((solo, nurse), services, on_date) is False
    assert _is_minimal_cover((nurse,), services, on_date) is False


def test_trim_groups_caps_cartesian_product():
    from dispatch.matching import _trim_groups

    groups = [
        [make_provider(id=f"a{i}") for i in range(10)],
        [make_provider(id=f"b{i}") for i in range(10)],
    ]
    same, trimmed = _trim_groups(groups, 10_000)
    assert trimmed is False
    assert same == groups
    capped, trimmed = _trim_groups(groups, 12)
    assert trimmed is True
    assert all(len(group) <= 4 for group in capped)


def test_cartesian_limit_flags_truncation(monkeypatch):
    from dispatch import matching as matching_mod

    monkeypatch.setattr(matching_mod, "MAX_TEAM_CARTESIAN", 4)
    nurses = [
        make_provider(id=f"n{i}", name=f"Nurse {i}", current_load=i % 3)
        for i in range(8)
    ]
    techs = [
        make_provider(
            id=f"x{i}",
            name=f"Tech {i}",
            skills=["xray"],
            credentials=[cred("xray_license")],
            current_load=i % 3,
        )
        for i in range(8)
    ]
    result = match_request(
        make_request(services=["injection", "x-ray"]), nurses + techs
    )
    assert any(flag.code == "roster_truncated" for flag in result.conflicts)
    assert result.recommended is not None


def test_window_mismatch_flag_is_capped():
    nurses = [
        make_provider(
            id=f"n{i}",
            name=f"Morning {i}",
            availability=[window(8, 0, 11, 0)],
        )
        for i in range(20)
    ]
    techs = [
        make_provider(
            id=f"x{i}",
            name=f"Afternoon {i}",
            skills=["xray"],
            credentials=[cred("xray_license")],
            availability=[window(13, 0, 18, 0)],
        )
        for i in range(20)
    ]
    request = make_request(
        services=["injection", "x-ray"],
        window=window(9, 0, 16, 0),
        duration_minutes=45,
    )
    result = match_request(request, nurses + techs)
    mismatch = [flag for flag in result.conflicts if flag.code == "window_mismatch"]
    assert 1 <= len(mismatch) <= 16
    assert result.recommended is None
