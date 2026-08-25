"""openFDA drug enforcement / recall adapter (FDA, keyless)."""

from __future__ import annotations

from rxsafety.httputil import quote
from rxsafety.models import RawSource
from rxsafety.sources.base import fetch_payload

ENFORCEMENT_URL = (
    "https://api.fda.gov/drug/enforcement.json?search=product_description:{name}&limit=5"
)


class OpenFdaEnforcementAdapter:
    name = "openfda_enforcement"

    def url_for(self, identifier: str) -> str:
        return ENFORCEMENT_URL.format(name=quote(identifier))

    def fetch(self, identifier: str, *, live: bool | None = None) -> RawSource:
        drug = identifier.strip()
        return fetch_payload(
            source=self.name,
            identifier=drug,
            url=self.url_for(drug),
            live=live,
        )
