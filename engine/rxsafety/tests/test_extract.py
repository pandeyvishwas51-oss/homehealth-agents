from __future__ import annotations

from types import SimpleNamespace

import pytest

from rxsafety.extract.card import build_card
from rxsafety.extract.configs import default_extractors
from rxsafety.extract.field import FieldExtractor, as_text
from rxsafety.extract.judgment import judge_messy_fields
from rxsafety.models import ContractSpec, FieldExtractorConfig, HomeCareLevel, Severity
from rxsafety.sources.openfda_enforcement import OpenFdaEnforcementAdapter
from rxsafety.sources.openfda_label import OpenFdaLabelAdapter
from rxsafety.sources.rxnorm import RxNormAdapter


def test_field_extractor_locates_warfarin_boxed_warning() -> None:
    ext = default_extractors()["boxed_warning"]
    raw = OpenFdaLabelAdapter().fetch("warfarin", live=False)
    located = ext.locate(raw)
    assert located.empty is False
    assert "bleeding" in located.text.lower()
    contract = ext.check_contract(located, required_override=True)
    assert contract.ok


def test_field_extractor_empty_when_required_fails() -> None:
    cfg = FieldExtractorConfig(
        field_name="missing",
        source="openfda_label",
        locator_kind="json_key",
        locator="definitely_not_a_section",
        contract=ContractSpec(required=True),
    )
    ext = FieldExtractor(cfg)
    raw = OpenFdaLabelAdapter().fetch("ibuprofen", live=False)
    located = ext.locate(raw)
    assert located.empty
    assert ext.check_contract(located, required_override=True).ok is False


def test_warnings_alias_covers_warnings_and_cautions() -> None:
    ext = default_extractors()["warnings"]
    insulin = OpenFdaLabelAdapter().fetch("insulin", live=False)
    located = ext.locate(insulin)
    assert located.empty is False
    assert located.path_used == "warnings_and_cautions"


def test_rxcui_and_recall_contracts() -> None:
    rx = default_extractors()["rxcui"].locate(RxNormAdapter().fetch("methotrexate", live=False))
    assert rx.text == "6851"
    rec = default_extractors()["classification"].locate(
        OpenFdaEnforcementAdapter().fetch("vancomycin", live=False)
    )
    assert rec.text in {"Class I", "Class II", "Class III"}


def test_keyword_fallback_never_needs_a_key() -> None:
    result = judge_messy_fields(
        task="home_care_suitability",
        text="WARNING: fatal bleeding. Perform regular monitoring of INR. Oral tablet.",
        context={"route": "ORAL", "boxed_present": True, "requires_monitoring": True},
        force_offline=True,
    )
    assert result["level"] in {HomeCareLevel.NURSE_SUPERVISED.value, HomeCareLevel.CLINICIAN_ONLY.value}
    assert result["degraded"] is True
    assert result["model_used"] == "offline-rules"


def test_model_cannot_lower_home_care_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")

    def fake_llm(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content='{"level": "home_ok", "reasons": ["model wants home"], "explanation": "fine at home"}',
                        refusal=None,
                    ),
                )
            ]
        )

    result = judge_messy_fields(
        task="home_care_suitability",
        text="Boxed warning: fatal bleeding. INR monitoring required.",
        context={"route": "ORAL", "boxed_present": True, "requires_monitoring": True},
        force_offline=False,
        llm_call=fake_llm,
    )
    assert result["level"] != HomeCareLevel.HOME_OK.value
    assert result["degraded"] is False


def test_model_refusal_degrades_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")

    def fake_llm(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="content_filter",
                    message=SimpleNamespace(content="", refusal="refused"),
                )
            ]
        )

    result = judge_messy_fields(
        task="interaction_severity",
        text="Concomitant ibuprofen is contraindicated because of major bleeding.",
        context={"with_drug": "ibuprofen"},
        force_offline=False,
        llm_call=fake_llm,
    )
    assert result["refusal"] is True
    assert result["degraded"] is True
    assert result["severity"] == Severity.MAJOR.value


def test_model_exception_degrades_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")

    def fake_llm(**kwargs):
        raise RuntimeError("provider down")

    result = judge_messy_fields(
        task="home_care_suitability",
        text="Oral tablet. No boxed warning.",
        context={"route": "ORAL", "boxed_present": False},
        force_offline=False,
        llm_call=fake_llm,
    )
    assert result["degraded"] is True
    assert "provider down" in (result.get("model_error") or "")
    assert result["level"] == HomeCareLevel.HOME_OK.value


def test_build_card_is_cited_and_versioned() -> None:
    extractors = default_extractors()
    card = build_card(
        name="warfarin",
        rxnorm=RxNormAdapter().fetch("warfarin", live=False),
        label=OpenFdaLabelAdapter().fetch("warfarin", live=False),
        enforcement=OpenFdaEnforcementAdapter().fetch("warfarin", live=False),
        extractors=extractors,
        force_offline=True,
    )
    assert card.rxcui == "11289"
    assert card.boxed_warning.present is True
    assert card.boxed_warning.cite.source == "openfda_label"
    assert card.boxed_warning.cite.url.startswith("https://api.fda.gov/")
    assert card.interactions
    assert all(item.cite.source for item in card.interactions)
    assert card.home_care_suitability.level != HomeCareLevel.HOME_OK
    assert card.home_care_suitability.cites
    assert card.recalls
    assert card.knowledge_version
    assert card.confidence["boxed_warning"] > 0
    as_text(card.boxed_warning.text)


def test_ibuprofen_home_ok_without_boxed_warning() -> None:
    extractors = default_extractors()
    card = build_card(
        name="ibuprofen",
        rxnorm=RxNormAdapter().fetch("ibuprofen", live=False),
        label=OpenFdaLabelAdapter().fetch("ibuprofen", live=False),
        enforcement=OpenFdaEnforcementAdapter().fetch("ibuprofen", live=False),
        extractors=extractors,
        force_offline=True,
    )
    assert card.boxed_warning.present is False
    assert card.home_care_suitability.level == HomeCareLevel.HOME_OK
    assert card.administration.route.upper() == "ORAL"
