"""RxNorm / RxNav name normalization (NIH, keyless)."""

from __future__ import annotations

from rxsafety.httputil import quote
from rxsafety.models import RawSource
from rxsafety.sources.base import fetch_payload, load_fixture

RXCUI_URL = "https://rxnav.nlm.nih.gov/REST/rxcui.json?name={name}"
APPROX_URL = "https://rxnav.nlm.nih.gov/REST/approximateTerm.json?term={name}"


class RxNormAdapter:
    name = "rxnorm"

    def url_for(self, identifier: str) -> str:
        return RXCUI_URL.format(name=quote(identifier))

    def approx_url_for(self, identifier: str) -> str:
        return APPROX_URL.format(name=quote(identifier))

    def fetch(self, identifier: str, *, live: bool | None = None) -> RawSource:
        drug = identifier.strip()
        exact = fetch_payload(
            source="rxnorm",
            identifier=drug,
            url=self.url_for(drug),
            live=live,
        )
        rxcui = first_rxcui(exact.payload)
        if rxcui:
            return exact
        approx = fetch_payload(
            source="rxnorm_approx",
            identifier=drug,
            url=self.approx_url_for(drug),
            live=live,
        )
        # Keep both payloads so extractors can see the approximate candidates.
        merged = dict(approx.payload)
        merged["exact"] = exact.payload
        return RawSource(
            source="rxnorm_approx",
            identifier=drug,
            url=self.approx_url_for(drug),
            retrieved_at=approx.retrieved_at,
            payload=merged,
            live=approx.live,
            fixture_path=approx.fixture_path,
        )

    def fetch_approx(self, identifier: str, *, live: bool | None = None) -> RawSource:
        drug = identifier.strip()
        return fetch_payload(
            source="rxnorm_approx",
            identifier=drug,
            url=self.approx_url_for(drug),
            live=live,
        )


def first_rxcui(payload: dict) -> str:
    group = payload.get("idGroup") if isinstance(payload, dict) else None
    if not isinstance(group, dict):
        return ""
    ids = group.get("rxnormId")
    if isinstance(ids, list) and ids:
        value = ids[0]
        return str(value).strip() if value is not None else ""
    if isinstance(ids, str):
        return ids.strip()
    return ""


def first_approx_rxcui(payload: dict) -> str:
    group = payload.get("approximateGroup") if isinstance(payload, dict) else None
    if not isinstance(group, dict):
        return ""
    candidates = group.get("candidate")
    if not isinstance(candidates, list) or not candidates:
        return ""
    ranked = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        rxcui = str(item.get("rxcui") or "").strip()
        if not rxcui:
            continue
        try:
            rank = int(float(item.get("rank") or 999))
        except (TypeError, ValueError):
            rank = 999
        ranked.append((rank, rxcui))
    if not ranked:
        return ""
    ranked.sort()
    return ranked[0][1]


def resolve_name(raw: RawSource) -> tuple[str, str]:
    """Return (rxcui, resolved_from)."""
    rxcui = first_rxcui(raw.payload)
    if rxcui:
        return rxcui, "exact"
    rxcui = first_approx_rxcui(raw.payload)
    if rxcui:
        return rxcui, "approximate"
    exact = raw.payload.get("exact") if isinstance(raw.payload, dict) else None
    if isinstance(exact, dict):
        rxcui = first_rxcui(exact)
        if rxcui:
            return rxcui, "exact"
    return "", "unresolved"


def replay_rxnorm(identifier: str) -> dict:
    return load_fixture("rxnorm", identifier)
