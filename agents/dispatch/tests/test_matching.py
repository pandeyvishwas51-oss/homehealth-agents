"""Full coverage for deterministic matching and team assembly."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from dispatch.matching import (
    AREA_COORDS,
    CLOSE_CALL_DELTA,
    DEFAULT_UNKNOWN_AREA_KM,
    MAX_DISTANCE_KM,
    MAX_LOAD,
    TEAM_COORDINATION_PENALTY,
    availability_score,
    common_overlap,
    distance_km,
    intersect_interval_lists,
    load_score,
    longest_minutes,
    match_request,
    merge_intervals,
    proximity_score,
    score_provider,
    score_weights,
    total_overlap_minutes,
    windows_overlap,
)
from dispatch.models import (
    Booking,
    Priority,
    Provider,
    VisitRequest,
)

from tests.conftest import SAMPLES, cred, make_provider, make_request, window


def test_weights_sum_to_one():
    for priority in Priority:
        values = score_weights(priority)
        assert round(sum(values.values()), 10) == 1.0


def test_stat_puts_more_weight_on_proximity_than_routine():
    assert score_weights(Priority.STAT)["proximity"] > score_weights(Priority.ROUTINE)["proximity"]
    assert score_weights(Priority.ROUTINE)["load"] > score_weights(Priority.STAT)["load"]


def test_distance_same_area_is_zero():
    assert distance_km("999001", "999001") == 0.0


def test_distance_east_is_five_km():
    assert distance_km("999001", "999002") == pytest.approx(5.0)


def test_unknown_area_uses_default_distance():
    assert distance_km("000000", "999001") == DEFAULT_UNKNOWN_AREA_KM
    assert distance_km("999001", "nope") == DEFAULT_UNKNOWN_AREA_KM


def test_proximity_score_bounds():
    assert proximity_score(0) == 1.0
    assert proximity_score(MAX_DISTANCE_KM) == 0.0
    assert proximity_score(MAX_DISTANCE_KM + 3) == 0.0
    assert proximity_score(7.5) == pytest.approx(0.5)


def test_load_score_bounds():
    assert load_score(0) == 1.0
    assert load_score(-1) == 1.0
    assert load_score(MAX_LOAD) == 0.0
    assert load_score(MAX_LOAD + 2) == 0.0
    assert load_score(1) == pytest.approx(0.8)


def test_windows_overlap_and_touching():
    a = window(9, 0, 10, 30)
    b = window(10, 0, 12, 0)
    c = window(10, 30, 12, 0)
    assert windows_overlap(a, b) is True
    assert windows_overlap(a, c) is False


def test_merge_intervals_joins_overlap_and_touching():
    merged = merge_intervals(
        [window(8, 0, 10, 0), window(10, 0, 12, 0), window(14, 0, 16, 0)]
    )
    assert len(merged) == 2
    assert merged[0].start.hour == 8
    assert merged[0].end.hour == 12
    assert merge_intervals([]) == []


def test_intersect_interval_lists_empty_and_partial():
    assert intersect_interval_lists([], [window(9, 0, 12, 0)]) == []
    pieces = intersect_interval_lists(
        [window(8, 0, 10, 0), window(11, 0, 15, 0)],
        [window(9, 0, 12, 0)],
    )
    assert len(pieces) == 2
    assert pieces[0].start.hour == 9
    assert pieces[0].end.hour == 10
    assert pieces[1].start.hour == 11
    assert pieces[1].end.hour == 12


def test_total_overlap_sums_disjoint_clips():
    minutes = total_overlap_minutes(
        [window(8, 0, 10, 0), window(11, 0, 13, 0)],
        window(9, 0, 12, 0),
    )
    assert minutes == 120


def test_longest_minutes_empty_is_zero():
    assert longest_minutes([]) == 0


def test_availability_score_rejects_short_overlap():
    assert availability_score(30, 180, 45) == 0.0
    just_enough = availability_score(45, 180, 45)
    assert just_enough == pytest.approx(0.5 + 0.5 * (45 / 180))
    assert availability_score(180, 180, 45) == 1.0
    assert availability_score(45, 0, 45) == 0.0


def test_skill_coverage_full_and_eligible():
    provider = make_provider()
    request = make_request()
    candidate = score_provider(request, provider)
    assert candidate.eligible is True
    assert candidate.breakdown.skill_coverage == 1.0
    assert candidate.covered_skills == ["nursing"]


def test_missing_skill_rejected():
    provider = make_provider(skills=["xray"], credentials=[cred("xray_license")])
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is False
    assert any("missing skills" in reason for reason in candidate.reject_reasons)


def test_partial_skill_not_solo_for_infusion():
    provider = make_provider(skills=["nursing"], credentials=[cred("rn_license")])
    request = make_request(services=["infusion"])
    candidate = score_provider(request, provider)
    assert candidate.breakdown.skill_coverage == pytest.approx(0.5)
    assert candidate.eligible is False


def test_same_area_proximity_is_one():
    candidate = score_provider(make_request(), make_provider())
    assert candidate.breakdown.proximity == 1.0
    assert candidate.distance_km == 0.0


def test_far_area_low_proximity():
    provider = make_provider(home_area="999006")
    candidate = score_provider(make_request(area="999005"), provider)
    assert candidate.distance_km > 8
    assert candidate.breakdown.proximity < 0.5


def test_current_area_overrides_home():
    provider = make_provider(home_area="999005", current_area="999001")
    candidate = score_provider(make_request(area="999001"), provider)
    assert candidate.distance_km == 0.0


def test_unknown_request_area_flagged():
    result = match_request(make_request(area="888888"), [make_provider()])
    assert any(flag.code == "unknown_area" for flag in result.conflicts)


def test_availability_too_short_rejected():
    provider = make_provider(availability=[window(9, 0, 9, 20)])
    candidate = score_provider(make_request(duration_minutes=45), provider)
    assert candidate.eligible is False
    assert any("overlap" in reason for reason in candidate.reject_reasons)


def test_no_availability_rejected():
    provider = make_provider(availability=[window(14, 0, 18, 0)])
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is False
    assert candidate.overlap_minutes == 0


def test_duration_exactly_overlap_accepted():
    provider = make_provider(availability=[window(9, 0, 9, 45)])
    candidate = score_provider(make_request(duration_minutes=45), provider)
    assert candidate.eligible is True
    assert candidate.overlap_minutes == 45


def test_duration_one_minute_short_rejected():
    provider = make_provider(availability=[window(9, 0, 9, 44)])
    candidate = score_provider(make_request(duration_minutes=45), provider)
    assert candidate.eligible is False


def test_valid_credentials_pass():
    candidate = score_provider(make_request(), make_provider())
    assert candidate.breakdown.credentials == 1.0


def test_lapsed_credential_rejected():
    provider = make_provider(credentials=[cred("rn_license", "2026-01-15")])
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is False
    assert any("lapsed credentials" in reason for reason in candidate.reject_reasons)


def test_missing_credential_rejected():
    provider = make_provider(credentials=[])
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is False
    assert any("missing credentials" in reason for reason in candidate.reject_reasons)


def test_credential_expires_on_visit_day_accepted():
    provider = make_provider(credentials=[cred("rn_license", "2026-08-24")])
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is True


def test_credential_expired_yesterday_rejected():
    provider = make_provider(credentials=[cred("rn_license", "2026-08-23")])
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is False


def test_infusion_requires_both_credentials():
    only_rn = make_provider(
        id="prov-rn",
        skills=["nursing", "infusion"],
        credentials=[cred("rn_license")],
    )
    both = make_provider(
        id="prov-inf",
        skills=["nursing", "infusion"],
        credentials=[cred("rn_license"), cred("infusion_cert")],
    )
    request = make_request(services=["infusion"])
    assert score_provider(request, only_rn).eligible is False
    assert score_provider(request, both).eligible is True


def test_double_booked_rejected():
    provider = make_provider(
        bookings=[
            Booking(visit_id="vis-other", window=window(9, 0, 10, 30)),
        ]
    )
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is False
    assert any("double-booked" in reason for reason in candidate.reject_reasons)


def test_back_to_back_booking_allowed():
    provider = make_provider(
        bookings=[Booking(visit_id="vis-prior", window=window(8, 0, 9, 0))]
    )
    candidate = score_provider(make_request(), provider)
    assert candidate.eligible is True


def test_duplicate_provider_ids_raise():
    a = make_provider(id="dup")
    b = make_provider(id="dup", name="Other")
    with pytest.raises(ValueError, match="unique"):
        match_request(make_request(), [a, b])


def test_empty_providers_flags_no_eligible():
    result = match_request(make_request(), [])
    assert result.recommended is None
    assert result.candidates == []
    assert any(flag.code == "no_eligible_provider" for flag in result.conflicts)


def test_rank_order_is_deterministic():
    close = make_provider(id="prov-a", name="A", current_load=0)
    also = make_provider(id="prov-b", name="B", current_load=0)
    result = match_request(make_request(), [also, close])
    ids = [row.provider_id for row in result.candidates]
    assert ids == ["prov-a", "prov-b"]


def test_stat_prefers_closer_busy_over_far_free():
    local_busy = make_provider(
        id="prov-local",
        name="Local Busy",
        home_area="999001",
        current_load=5,
    )
    far_free = make_provider(
        id="prov-far",
        name="Far Free",
        home_area="999003",
        current_load=0,
    )
    request = make_request(priority="stat")
    result = match_request(request, [far_free, local_busy])
    assert result.recommended is not None
    assert result.recommended.members[0].provider_id == "prov-local"


def test_routine_prefers_far_free_over_maxed_local():
    local_busy = make_provider(
        id="prov-local",
        name="Local Busy",
        home_area="999001",
        current_load=5,
    )
    far_free = make_provider(
        id="prov-far",
        name="Far Free",
        home_area="999003",
        current_load=0,
    )
    request = make_request(priority="routine")
    result = match_request(request, [far_free, local_busy])
    assert result.recommended is not None
    assert result.recommended.members[0].provider_id == "prov-far"


def test_priority_does_not_change_hard_rejects():
    lapsed = make_provider(
        id="prov-lapsed",
        credentials=[cred("rn_license", "2026-01-01")],
    )
    for priority in ("routine", "urgent", "stat"):
        result = match_request(make_request(priority=priority), [lapsed])
        assert result.recommended is None
        assert result.candidates[0].eligible is False


def test_team_assembly_two_skills():
    nurse = make_provider(
        id="prov-nurse",
        name="Nurse",
        skills=["nursing"],
        home_area="999001",
    )
    tech = make_provider(
        id="prov-tech",
        name="Tech",
        skills=["xray"],
        home_area="999001",
        credentials=[cred("xray_license")],
    )
    request = make_request(services=["injection", "x-ray"])
    result = match_request(request, [nurse, tech])
    assert result.recommended is not None
    ids = result.recommended.member_ids
    assert ids == ("prov-nurse", "prov-tech")
    assigned = {
        member.provider_id: member.assigned_services
        for member in result.recommended.members
    }
    assert assigned["prov-nurse"] == ["injection"]
    assert assigned["prov-tech"] == ["x-ray"]


def test_team_windows_must_align():
    nurse = make_provider(
        id="prov-nurse",
        name="Morning Nurse",
        availability=[window(8, 0, 11, 0)],
    )
    tech = make_provider(
        id="prov-tech",
        name="Afternoon Tech",
        skills=["xray"],
        credentials=[cred("xray_license")],
        availability=[window(13, 0, 18, 0)],
    )
    request = make_request(
        services=["injection", "x-ray"],
        window=window(9, 0, 16, 0),
        duration_minutes=45,
    )
    result = match_request(request, [nurse, tech])
    assert result.recommended is None
    assert any(flag.code == "window_mismatch" for flag in result.conflicts)
    assert any(flag.code == "no_eligible_provider" for flag in result.conflicts)


def test_solo_covers_both_skills():
    solo = make_provider(
        id="prov-solo",
        name="Crosstrained",
        skills=["nursing", "xray"],
        credentials=[cred("rn_license"), cred("xray_license")],
    )
    request = make_request(services=["injection", "x-ray"])
    result = match_request(request, [solo])
    assert result.recommended is not None
    assert len(result.recommended.members) == 1
    assert set(result.recommended.members[0].assigned_services) == {
        "injection",
        "x-ray",
    }


def test_team_preferred_when_solo_is_loaded_and_far():
    solo = make_provider(
        id="prov-solo",
        name="Far Busy Crosstrain",
        skills=["nursing", "xray"],
        home_area="999004",
        credentials=[cred("rn_license"), cred("xray_license")],
        current_load=4,
        availability=[window(8, 0, 18, 0)],
    )
    nurse = make_provider(
        id="prov-nurse",
        name="Local Nurse",
        home_area="999003",
        current_load=1,
    )
    tech = make_provider(
        id="prov-tech",
        name="Local Tech",
        skills=["xray"],
        home_area="999003",
        credentials=[cred("xray_license")],
        current_load=0,
    )
    request = make_request(
        area="999003",
        services=["injection", "x-ray"],
        priority="urgent",
        duration_minutes=60,
    )
    result = match_request(request, [solo, nurse, tech])
    assert result.recommended is not None
    assert result.recommended.member_ids == ("prov-nurse", "prov-tech")
    assert result.recommended.score > max(
        team.score for team in result.teams if team.member_ids == ("prov-solo",)
    )


def test_three_service_team_and_solo():
    nurse = make_provider(id="n", name="N")
    tech = make_provider(
        id="x",
        name="X",
        skills=["xray"],
        credentials=[cred("xray_license")],
    )
    infusion = make_provider(
        id="i",
        name="I",
        skills=["nursing", "infusion"],
        credentials=[cred("rn_license"), cred("infusion_cert")],
    )
    request = make_request(
        services=["injection", "x-ray", "infusion"],
        duration_minutes=45,
    )
    result = match_request(request, [nurse, tech, infusion])
    assert result.recommended is not None
    assert set(result.recommended.member_ids) == {"x", "i"}


def test_close_call_when_scores_near():
    a = make_provider(id="prov-a", name="Ann", current_load=0)
    b = make_provider(id="prov-b", name="Bea", current_load=0)
    result = match_request(make_request(), [a, b])
    assert result.close_call is True
    assert result.close_call_with is not None
    assert any(flag.code == "close_call" for flag in result.conflicts)
    gap = result.teams[0].score - result.teams[1].score
    assert gap <= CLOSE_CALL_DELTA


def test_not_close_call_when_gap_large():
    local = make_provider(id="prov-local", current_load=0, home_area="999001")
    far = make_provider(id="prov-far", current_load=5, home_area="999006")
    result = match_request(make_request(), [local, far])
    assert result.close_call is False
    assert result.teams[0].members[0].provider_id == "prov-local"


def test_high_load_flag_on_recommended():
    busy = make_provider(id="prov-busy", current_load=4)
    result = match_request(make_request(), [busy])
    assert any(flag.code == "high_load" for flag in result.conflicts)


def test_tight_window_flag():
    provider = make_provider(availability=[window(9, 0, 9, 50)])
    result = match_request(make_request(duration_minutes=45), [provider])
    assert result.recommended is not None
    assert any(flag.code == "tight_window" for flag in result.conflicts)


def test_lapsed_nearby_surfaces_conflict():
    good = make_provider(id="prov-good", home_area="999002")
    lapsed = make_provider(
        id="prov-lapsed",
        name="Lapsed RN",
        home_area="999001",
        credentials=[cred("rn_license", "2026-01-01")],
    )
    result = match_request(make_request(), [good, lapsed])
    assert any(
        flag.code == "lapsed_credential" and flag.provider_id == "prov-lapsed"
        for flag in result.conflicts
    )
    assert result.recommended is not None
    assert result.recommended.members[0].provider_id == "prov-good"


def test_double_booked_skill_holder_flagged():
    free = make_provider(id="prov-free")
    booked = make_provider(
        id="prov-booked",
        name="Booked RN",
        bookings=[Booking(visit_id="vis-old", window=window(9, 30, 10, 30))],
    )
    result = match_request(make_request(), [free, booked])
    assert any(
        flag.code == "double_booked" and flag.provider_id == "prov-booked"
        for flag in result.conflicts
    )


def test_no_availability_flag_for_skilled_provider():
    morning = make_provider(id="prov-am", availability=[window(8, 0, 12, 0)])
    afternoon = make_provider(
        id="prov-pm",
        name="Afternoon RN",
        availability=[window(14, 0, 18, 0)],
    )
    result = match_request(make_request(), [morning, afternoon])
    assert any(
        flag.code == "no_availability" and flag.provider_id == "prov-pm"
        for flag in result.conflicts
    )


def test_coordination_penalty_applied():
    nurse = make_provider(id="n", name="N")
    tech = make_provider(
        id="x",
        name="X",
        skills=["xray"],
        credentials=[cred("xray_license")],
    )
    request = make_request(services=["injection", "x-ray"])
    result = match_request(request, [nurse, tech])
    mean = sum(member.score for member in result.recommended.members) / 2
    assert result.recommended.score == round(mean - TEAM_COORDINATION_PENALTY, 4)


def test_common_overlap_shrinks_with_second_person():
    a = make_provider(id="a", availability=[window(8, 0, 12, 0)])
    b = make_provider(id="b", availability=[window(10, 0, 16, 0)])
    shared = common_overlap([a, b], window(9, 0, 15, 0))
    assert len(shared) == 1
    assert shared[0].start == datetime(2026, 8, 24, 10, 0)
    assert shared[0].end == datetime(2026, 8, 24, 12, 0)


def test_blood_draw_uses_phlebotomy():
    phleb = make_provider(
        id="prov-phleb",
        skills=["phlebotomy"],
        credentials=[cred("phlebotomy_cert")],
    )
    nurse = make_provider(id="prov-rn")
    request = make_request(services=["blood_draw"])
    result = match_request(request, [nurse, phleb])
    assert result.recommended.members[0].provider_id == "prov-phleb"


def test_vitals_covered_by_nursing():
    result = match_request(make_request(services=["vitals"]), [make_provider()])
    assert result.recommended is not None


def test_area_map_has_eight_pincodes():
    assert len(AREA_COORDS) == 8


def test_score_provider_empty_service_list_is_vacuously_eligible():
    candidate = score_provider(make_request(), make_provider(), services=[])
    assert candidate.breakdown.skill_coverage == 1.0
    assert candidate.eligible is True


def test_assign_services_skips_uncovered_service():
    from dispatch.matching import _assign_services

    nurse = make_provider(id="n")
    request = make_request(services=["injection", "x-ray"])
    role_scores = {"n": {"injection": score_provider(request, nurse, ["injection"])}}
    assigned = _assign_services([nurse], request, role_scores)
    assert assigned["n"] == ["injection"]


def _providers() -> list[Provider]:
    payload = json.loads((SAMPLES / "providers.json").read_text())
    return [Provider.model_validate(row) for row in payload["providers"]]


def _visit(name: str) -> VisitRequest:
    return VisitRequest.model_validate_json((SAMPLES / name).read_text())


def test_sample_injection_picks_asha():
    result = match_request(_visit("visit_injection.json"), _providers())
    assert result.recommended is not None
    assert result.recommended.members[0].provider_id == "prov-asha"
    jin = next(c for c in result.candidates if c.provider_id == "prov-jin")
    assert jin.eligible is False


def test_sample_multi_picks_team_not_vikram():
    result = match_request(_visit("visit_multi.json"), _providers())
    assert result.recommended is not None
    ids = set(result.recommended.member_ids)
    assert ids == {"prov-asha", "prov-leena"}
    assert "prov-vikram" not in ids


def test_sample_lapsed_skips_tara():
    result = match_request(_visit("visit_lapsed.json"), _providers())
    assert result.recommended is not None
    assert result.recommended.members[0].provider_id != "prov-tara"
    assert any(
        flag.code == "lapsed_credential" and flag.provider_id == "prov-tara"
        for flag in result.conflicts
    )


def test_redundant_third_member_not_a_minimal_team():
    nurse = make_provider(id="n")
    tech = make_provider(
        id="x",
        skills=["xray"],
        credentials=[cred("xray_license")],
    )
    extra = make_provider(id="n2", name="Second Nurse", current_load=3)
    request = make_request(services=["injection", "x-ray"])
    result = match_request(request, [nurse, tech, extra])
    sizes = {len(team.members) for team in result.teams}
    assert 3 not in sizes


def test_two_techs_do_not_cover_injection():
    t1 = make_provider(
        id="x1", skills=["xray"], credentials=[cred("xray_license")]
    )
    t2 = make_provider(
        id="x2",
        skills=["xray"],
        home_area="999002",
        credentials=[cred("xray_license")],
    )
    result = match_request(make_request(services=["injection", "x-ray"]), [t1, t2])
    assert result.recommended is None
    assert any(flag.code == "no_eligible_provider" for flag in result.conflicts)


def test_merge_overlapping_intervals():
    merged = merge_intervals([window(8, 0, 11, 0), window(10, 0, 12, 0)])
    assert len(merged) == 1
    assert merged[0].end.hour == 12


def test_dedupe_flags_skips_identical_rows():
    from dispatch.matching import dedupe_flags
    from dispatch.models import ConflictFlag

    flag = ConflictFlag(code="close_call", message="tie", provider_id=None)
    out = dedupe_flags([flag, flag])
    assert len(out) == 1


def test_team_skipped_when_assignment_drops_a_member(monkeypatch):
    from dispatch import matching as matching_mod

    nurse = make_provider(id="n")
    tech = make_provider(
        id="x",
        skills=["xray"],
        credentials=[cred("xray_license")],
    )
    real = matching_mod._assign_services

    def fake(members, request, role_scores):
        assigned = real(members, request, role_scores)
        if len(members) == 2:
            first = next(iter(assigned))
            assigned[first] = []
        return assigned

    monkeypatch.setattr(matching_mod, "_assign_services", fake)
    result = match_request(
        make_request(services=["injection", "x-ray"]), [nurse, tech]
    )
    assert all(len(team.members) != 2 for team in result.teams)
