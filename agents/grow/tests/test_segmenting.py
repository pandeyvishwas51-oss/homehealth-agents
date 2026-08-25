from datetime import date, timedelta
from pathlib import Path

from grow.cli import load_intake
from grow.models import Patient, Segment
from grow.segmenting import (
    DEFAULT_SERVICE_VALUES,
    SegmentConfig,
    build_plan,
    classify,
    consented,
    days_since,
    excluded_from_outreach,
    frequency_component,
    group_segments,
    is_reactivation_segment,
    rank_reactivation,
    recency_component,
    referral_eligible,
    score_parts,
    score_reactivation,
    select_referrals,
    service_value,
)
from helpers import AS_OF, make_patient

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "patients.json"


def test_days_since_is_calendar_difference(config: SegmentConfig) -> None:
    patient = make_patient("P-1", days=12, visits=4)
    assert days_since(patient, config.as_of) == 12


def test_classify_new_when_few_visits_and_recent(config: SegmentConfig) -> None:
    assert classify(make_patient("N", days=0, visits=1), config) is Segment.NEW
    assert classify(make_patient("N2", days=30, visits=2), config) is Segment.NEW


def test_classify_active_when_regular_and_recent(config: SegmentConfig) -> None:
    assert classify(make_patient("A", days=0, visits=3), config) is Segment.ACTIVE
    assert classify(make_patient("A2", days=30, visits=5), config) is Segment.ACTIVE


def test_classify_lapsing_when_regular_inside_lapse_window(config: SegmentConfig) -> None:
    assert classify(make_patient("L", days=31, visits=3), config) is Segment.LAPSING
    assert classify(make_patient("L2", days=90, visits=6), config) is Segment.LAPSING


def test_classify_churned_when_regular_past_lapse_window(config: SegmentConfig) -> None:
    assert classify(make_patient("C", days=91, visits=3), config) is Segment.CHURNED


def test_classify_stale_infrequent_patient_is_churned(config: SegmentConfig) -> None:
    assert classify(make_patient("C2", days=40, visits=2), config) is Segment.CHURNED
    assert classify(make_patient("C3", days=200, visits=1), config) is Segment.CHURNED


def test_consented_requires_true_flag() -> None:
    assert consented(make_patient("Y", days=1, visits=4, opted_in=True)) is True
    assert consented(make_patient("N", days=1, visits=4, opted_in=False)) is False


def test_service_value_empty_unknown_and_known() -> None:
    assert service_value([]) == 0.30
    assert service_value(["not_a_real_service"]) == 0.40
    assert service_value(["nursing"]) == DEFAULT_SERVICE_VALUES["nursing"]
    assert service_value(["general", "infusion"]) == DEFAULT_SERVICE_VALUES["infusion"]
    assert service_value(["nursing"], table={"nursing": 0.11}) == 0.11


def test_recency_and_frequency_components() -> None:
    assert recency_component(0) == 1.0
    assert recency_component(-5) == 1.0
    assert recency_component(30) < recency_component(10)
    assert frequency_component(0) == 0.0
    assert frequency_component(-2) == 0.0
    assert frequency_component(12) == 1.0
    assert frequency_component(40) == 1.0
    assert frequency_component(6) == 0.5


def test_score_prefers_recent_frequent_high_value(config: SegmentConfig) -> None:
    recent = make_patient("R", days=40, visits=10, services=["infusion"])
    stale = make_patient("S", days=200, visits=10, services=["infusion"])
    frequent = make_patient("F", days=40, visits=12, services=["general"])
    rare = make_patient("Q", days=40, visits=3, services=["general"])
    valuable = make_patient("V", days=40, visits=6, services=["post_surgical"])
    cheap = make_patient("K", days=40, visits=6, services=["diagnostics"])
    assert score_parts(recent, config)[3] > score_parts(stale, config)[3]
    assert score_parts(frequent, config)[3] > score_parts(rare, config)[3]
    assert score_parts(valuable, config)[3] > score_parts(cheap, config)[3]


def test_reactivation_reasons_cover_history_and_service_branches(config: SegmentConfig) -> None:
    high = score_reactivation(
        make_patient("H", days=40, visits=11, services=["post_surgical"]),
        config,
    )
    assert high.segment is Segment.LAPSING
    assert any("regular patient" in item for item in high.reasons)
    assert any("high visit history" in item for item in high.reasons)
    assert any("higher-value" in item for item in high.reasons)

    mid = score_reactivation(
        make_patient("M", days=120, visits=4, services=["physiotherapy"]),
        config,
    )
    assert mid.segment is Segment.CHURNED
    assert any("past the" in item for item in mid.reasons)
    assert any("was regular" in item for item in mid.reasons)
    assert any("services used" in item for item in mid.reasons)

    low = score_reactivation(
        make_patient("L", days=120, visits=1, services=[]),
        config,
    )
    assert any("few prior visits" in item for item in low.reasons)
    assert any("no service types" in item for item in low.reasons)


def test_is_reactivation_segment() -> None:
    assert is_reactivation_segment(Segment.LAPSING) is True
    assert is_reactivation_segment(Segment.CHURNED) is True
    assert is_reactivation_segment(Segment.ACTIVE) is False
    assert is_reactivation_segment(Segment.NEW) is False


def test_referral_eligible_gates(config: SegmentConfig) -> None:
    active_happy = make_patient("A", days=5, visits=6, satisfaction=4.0)
    assert referral_eligible(active_happy, Segment.ACTIVE, config) is True
    assert referral_eligible(active_happy, Segment.NEW, config) is False
    assert (
        referral_eligible(
            make_patient("X", days=5, visits=6, satisfaction=4.0, opted_in=False),
            Segment.ACTIVE,
            config,
        )
        is False
    )
    assert (
        referral_eligible(
            make_patient("Y", days=5, visits=6, satisfaction=None),
            Segment.ACTIVE,
            config,
        )
        is False
    )
    assert (
        referral_eligible(
            make_patient("Z", days=5, visits=6, satisfaction=3.9),
            Segment.ACTIVE,
            config,
        )
        is False
    )


def test_group_segments_lists_every_id(roster: list[Patient], config: SegmentConfig) -> None:
    grouped = group_segments(roster, config)
    listed = [pid for ids in grouped.values() for pid in ids]
    assert sorted(listed) == sorted(p.id for p in roster)
    assert "P-ACT-NO" in grouped["active"]
    assert grouped["new"] == ["P-NEW-1", "P-NEW-SAT"]


def test_rank_reactivation_skips_active_new_and_opted_out(
    roster: list[Patient], config: SegmentConfig
) -> None:
    ranked = rank_reactivation(roster, config)
    ids = [row.patient_id for row in ranked]
    assert ids[0] == "P-LAP-HI"
    assert "P-CHU-HI" in ids
    assert "P-LAP-LO" in ids
    assert "P-ACT-HI" not in ids
    assert "P-NEW-1" not in ids
    assert "P-ACT-NO" not in ids
    scores = [row.score for row in ranked]
    assert scores == sorted(scores, reverse=True)


def test_select_referrals_requires_active_satisfied_consent(
    roster: list[Patient], config: SegmentConfig
) -> None:
    referrals = select_referrals(roster, config)
    ids = [row.patient_id for row in referrals]
    assert ids == ["P-ACT-HI"]
    assert "P-ACT-NO" not in ids
    assert "P-NEW-SAT" not in ids
    assert "P-ACT-LO" not in ids
    assert any("established history" in item for item in referrals[0].reasons)


def test_select_referrals_omits_established_history_below_six(config: SegmentConfig) -> None:
    modest = make_patient("P-MODEST", days=5, visits=3, satisfaction=4.5)
    chosen = select_referrals([modest], config)
    assert len(chosen) == 1
    assert all("established history" not in item for item in chosen[0].reasons)


def test_excluded_from_outreach_lists_opted_out_ids(roster: list[Patient]) -> None:
    assert excluded_from_outreach(roster) == ["P-ACT-NO"]


def test_opted_out_patient_never_appears_in_outreach_lists(
    roster: list[Patient], config: SegmentConfig
) -> None:
    plan = build_plan(roster, config)
    opted_out = {p.id for p in roster if not p.opted_in}
    assert opted_out == {"P-ACT-NO"}
    outreach = (
        {row.patient_id for row in plan.reactivation}
        | {row.patient_id for row in plan.referrals}
        | {row.patient_id for row in plan.drafts}
    )
    assert outreach.isdisjoint(opted_out)
    assert plan.excluded_from_outreach == ["P-ACT-NO"]
    assert "P-ACT-NO" in plan.segments["active"]


def test_build_plan_counts_and_windows(roster: list[Patient], config: SegmentConfig) -> None:
    plan = build_plan(roster, config)
    assert plan.as_of == AS_OF
    assert plan.windows["active_days"] == 30
    assert plan.windows["lapse_days"] == 90
    assert plan.counts["total"] == len(roster)
    assert plan.counts["opted_in"] == len(roster) - 1
    assert plan.counts["reactivation"] == len(plan.reactivation)
    assert plan.counts["referrals"] == 1
    assert plan.drafts == []


def test_patient_normalizes_service_type_labels() -> None:
    patient = Patient(
        id="P-X",
        last_visit=AS_OF,
        visit_count=3,
        service_types=[" Wound Care ", "wound_care", "NURSING"],
        area="Harbourview",
        opted_in=True,
    )
    assert patient.service_types == ["wound_care", "nursing"]


def test_rank_sort_is_stable_on_tied_score(config: SegmentConfig) -> None:
    twins = [
        make_patient("P-B", days=50, visits=6, services=["nursing"]),
        make_patient("P-A", days=50, visits=6, services=["nursing"]),
    ]
    ranked = rank_reactivation(twins, config)
    assert [row.patient_id for row in ranked] == ["P-A", "P-B"]


def test_sample_file_excludes_the_non_consented_patient() -> None:
    patients, as_of = load_intake(SAMPLES)
    assert as_of == date(2026, 8, 22)
    opted_out = [p.id for p in patients if not p.opted_in]
    assert opted_out == ["P-1003"]
    plan = build_plan(patients, SegmentConfig(as_of=as_of or AS_OF))
    outreach = {row.patient_id for row in plan.reactivation} | {
        row.patient_id for row in plan.referrals
    }
    assert "P-1003" not in outreach
    assert "P-1003" in plan.segments["active"]
    assert plan.segments["new"] == ["P-1008", "P-1009"]
    assert "P-1001" in [row.patient_id for row in plan.referrals]
    assert plan.reactivation[0].patient_id == "P-1004"


def test_default_service_table_is_copied() -> None:
    config = SegmentConfig(as_of=AS_OF)
    assert config.service_values["nursing"] == DEFAULT_SERVICE_VALUES["nursing"]
    config.service_values["nursing"] = 0.01
    assert DEFAULT_SERVICE_VALUES["nursing"] != 0.01


def test_future_last_visit_counts_as_recent(config: SegmentConfig) -> None:
    future = Patient(
        id="P-FUT",
        last_visit=config.as_of + timedelta(days=2),
        visit_count=4,
        service_types=["nursing"],
        area="Lakeside",
        opted_in=True,
    )
    assert classify(future, config) is Segment.ACTIVE
    assert recency_component(days_since(future, config.as_of)) == 1.0
