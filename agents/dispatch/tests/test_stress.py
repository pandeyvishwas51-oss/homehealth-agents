"""Large inputs: many providers, long strings, extreme dates. No network."""

from __future__ import annotations

import json
import time
from datetime import date, datetime

from dispatch.agent import run
from dispatch.audit import record_recommendation
from dispatch.matching import match_request, score_provider
from dispatch.models import DispatchPlan, TimeWindow, VisitRequest
from tests.conftest import cred, make_provider, make_request, window


def _nurses(count: int, *, load: int = 0, area: str = "999006"):
    return [
        make_provider(
            id=f"prov-n-{i:04d}",
            name=f"Nurse {i:04d}",
            home_area=area,
            current_load=load,
        )
        for i in range(count)
    ]


def test_fifteen_hundred_providers_picks_best_and_finishes():
    crowd = _nurses(1499, load=5, area="999006")
    best = make_provider(
        id="prov-best",
        name="Best RN",
        home_area="999001",
        current_load=0,
    )
    request = make_request()
    started = time.monotonic()
    result = match_request(request, crowd + [best])
    elapsed = time.monotonic() - started
    assert elapsed < 8.0
    assert result.recommended is not None
    assert result.recommended.members[0].provider_id == "prov-best"
    assert len(result.candidates) == 1500
    ids = [row.provider_id for row in result.candidates]
    assert len(ids) == len(set(ids))


def test_two_skill_roster_caps_search_and_keeps_best_pair():
    nurses = _nurses(80, load=5, area="999006")
    techs = [
        make_provider(
            id=f"prov-x-{i:04d}",
            name=f"Tech {i:04d}",
            skills=["xray"],
            home_area="999006",
            credentials=[cred("xray_license")],
            current_load=5,
        )
        for i in range(80)
    ]
    local_nurse = make_provider(
        id="prov-local-n",
        name="Local Nurse",
        home_area="999001",
        current_load=0,
    )
    local_tech = make_provider(
        id="prov-local-x",
        name="Local Tech",
        skills=["xray"],
        home_area="999001",
        credentials=[cred("xray_license")],
        current_load=0,
    )
    request = make_request(services=["injection", "x-ray"])
    started = time.monotonic()
    result = match_request(
        request, nurses + techs + [local_nurse, local_tech]
    )
    elapsed = time.monotonic() - started
    assert elapsed < 8.0
    assert result.recommended is not None
    assert set(result.recommended.member_ids) == {"prov-local-n", "prov-local-x"}
    assert any(flag.code == "roster_truncated" for flag in result.conflicts)


def test_very_long_strings_do_not_break_plan_or_audit(tmp_path):
    blob = "A" * 20000 + " 😀 " + "क" * 1000
    request = make_request(special_instructions=blob, patient_label="P-" + "x" * 4000)
    provider = make_provider(name="N-" + "y" * 4000, notes=blob)
    plan = run(
        request,
        [provider],
        use_llm=False,
        audit_path=tmp_path / "long.jsonl",
    )
    assert blob[:20] in plan.special_instructions
    summary = plan.to_summary()
    assert "Dispatch plan" in summary
    line = (tmp_path / "long.jsonl").read_text(encoding="utf-8").strip()
    payload = json.loads(line)
    assert payload["request_id"] == request.id
    assert len(line) > 20000


def test_datetime_min_max_window_still_scores():
    huge = TimeWindow(start=datetime.min, end=datetime.max)
    request = VisitRequest(
        id="vis-span",
        patient_label="Patient-Span",
        area="999001",
        services=["injection"],
        window=huge,
        duration_minutes=45,
    )
    provider = make_provider(
        availability=[TimeWindow(start=datetime.min, end=datetime.max)]
    )
    candidate = score_provider(request, provider)
    assert candidate.eligible is True
    assert candidate.overlap_minutes > 45


def test_credential_on_visit_date_boundaries():
    request = make_request()
    on_day = make_provider(credentials=[cred("rn_license", "2026-08-24")])
    before = make_provider(
        id="prov-before",
        credentials=[cred("rn_license", "2026-08-23")],
    )
    assert score_provider(request, on_day).eligible is True
    assert score_provider(request, before).eligible is False


def test_empty_availability_and_empty_skills_rejected_as_ineligible():
    no_slots = make_provider(id="prov-none", availability=[])
    no_skills = make_provider(id="prov-skillless", skills=[])
    request = make_request()
    assert score_provider(request, no_slots).eligible is False
    assert score_provider(request, no_skills).eligible is False
    result = match_request(request, [no_slots, no_skills])
    assert result.recommended is None


def test_tuple_providers_accepted():
    result = match_request(make_request(), (make_provider(),))
    assert result.recommended is not None


def test_audit_appends_under_many_runs(tmp_path):
    path = tmp_path / "many.jsonl"
    request = make_request()
    providers = [make_provider()]
    plan = DispatchPlan(
        request_id=request.id,
        recommended=[],
        explanation="none",
        explanation_source="rules",
    )
    for _ in range(200):
        record_recommendation(
            request=request, providers=providers, plan=plan, path=path
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200
    json.loads(lines[-1])


def test_control_characters_in_jsonl_are_escaped(tmp_path):
    request = make_request(special_instructions="a\x00b\nc\rd")
    run(request, [make_provider()], use_llm=False, audit_path=tmp_path / "c.jsonl")
    raw = (tmp_path / "c.jsonl").read_text(encoding="utf-8")
    payload = json.loads(raw)
    assert "\x00" in payload["inputs"]["request"]["special_instructions"]
