from __future__ import annotations

import pytest

from rxsafety.httputil import SourceError, live_enabled
from rxsafety.sources.openfda_enforcement import OpenFdaEnforcementAdapter
from rxsafety.sources.openfda_label import OpenFdaLabelAdapter
from rxsafety.sources.rxnorm import RxNormAdapter, first_rxcui, resolve_name

DRUGS = ["warfarin", "ibuprofen", "insulin", "amoxicillin", "methotrexate", "vancomycin"]
RXCUIS = {
    "warfarin": "11289",
    "ibuprofen": "5640",
    "insulin": "253182",
    "amoxicillin": "723",
    "methotrexate": "6851",
    "vancomycin": "11124",
}


@pytest.mark.parametrize("drug", DRUGS)
def test_rxnorm_fixture_resolves_rxcui(drug: str) -> None:
    raw = RxNormAdapter().fetch(drug, live=False)
    assert raw.live is False
    assert raw.fixture_path
    rxcui, how = resolve_name(raw)
    assert rxcui == RXCUIS[drug]
    assert how == "exact"
    assert first_rxcui(raw.payload) == RXCUIS[drug]


@pytest.mark.parametrize("drug", DRUGS)
def test_openfda_label_fixture_has_results(drug: str) -> None:
    raw = OpenFdaLabelAdapter().fetch(drug, live=False)
    assert raw.records()
    doc = raw.document()
    assert "openfda" in doc
    assert raw.url.startswith("https://api.fda.gov/drug/label.json")


@pytest.mark.parametrize("drug", DRUGS)
def test_openfda_enforcement_fixture_has_recalls(drug: str) -> None:
    raw = OpenFdaEnforcementAdapter().fetch(drug, live=False)
    records = raw.records()
    assert records
    assert records[0].get("classification")
    assert records[0].get("reason_for_recall")


def test_missing_fixture_does_not_hit_network() -> None:
    with pytest.raises(SourceError, match="No recorded fixture"):
        RxNormAdapter().fetch("not-a-real-fixture-drug-xyz", live=False)


def test_live_flag_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RXSAFETY_LIVE", raising=False)
    assert live_enabled() is False
    monkeypatch.setenv("RXSAFETY_LIVE", "1")
    assert live_enabled() is True


def test_live_path_uses_http_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    def fake_get(url: str, timeout: int = 20):
        captured["url"] = url
        return {"idGroup": {"rxnormId": ["11289"]}}

    monkeypatch.setattr("rxsafety.sources.base.get_json", fake_get)
    raw = RxNormAdapter().fetch("warfarin", live=True)
    assert raw.live is True
    assert "rxcui.json" in captured["url"]
    assert resolve_name(raw)[0] == "11289"


def test_rxnorm_approx_url_is_wired() -> None:
    url = RxNormAdapter().approx_url_for("warfarin")
    assert "approximateTerm.json" in url
    approx = RxNormAdapter().fetch_approx("warfarin", live=False)
    assert approx.payload.get("approximateGroup")
