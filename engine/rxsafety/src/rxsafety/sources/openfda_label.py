"""openFDA drug label adapter (FDA, keyless)."""

from __future__ import annotations

from rxsafety.httputil import quote
from rxsafety.models import RawSource
from rxsafety.sources.base import fetch_payload

LABEL_URL = (
    "https://api.fda.gov/drug/label.json?search=openfda.generic_name:{name}&limit=1"
)


class OpenFdaLabelAdapter:
    name = "openfda_label"

    def url_for(self, identifier: str) -> str:
        return LABEL_URL.format(name=quote(identifier))

    def fetch(self, identifier: str, *, live: bool | None = None) -> RawSource:
        drug = identifier.strip()
        return fetch_payload(
            source=self.name,
            identifier=drug,
            url=self.url_for(drug),
            live=live,
        )
