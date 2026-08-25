"""Source adapter interface and fixture replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from rxsafety.httputil import SourceError, get_json, live_enabled

__all__ = ["SourceAdapter", "SourceError", "load_fixture", "fetch_payload", "load_json_path"]
from rxsafety.models import RawSource, utcnow, isoformat
from rxsafety.paths import fixture_path


class SourceAdapter(Protocol):
    name: str

    def fetch(self, identifier: str) -> RawSource: ...

    def url_for(self, identifier: str) -> str: ...


def load_fixture(source: str, identifier: str) -> dict[str, Any]:
    path = fixture_path(source, identifier)
    if not path.is_file():
        raise SourceError(
            f"No recorded fixture for {source}/{identifier} at {path}. "
            f"Pass --live or set RXSAFETY_LIVE=1 to fetch the public API."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SourceError(f"Fixture is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise SourceError(f"Fixture must be a JSON object: {path}")
    return payload


def fetch_payload(
    *,
    source: str,
    identifier: str,
    url: str,
    live: bool | None = None,
) -> RawSource:
    is_live = live_enabled(live)
    if is_live:
        payload = get_json(url)
        return RawSource(
            source=source,
            identifier=identifier,
            url=url,
            retrieved_at=isoformat(utcnow()),
            payload=payload,
            live=True,
            fixture_path=None,
        )
    path = fixture_path(source, identifier)
    payload = load_fixture(source, identifier)
    return RawSource(
        source=source,
        identifier=identifier,
        url=url,
        retrieved_at=isoformat(utcnow()),
        payload=payload,
        live=False,
        fixture_path=str(path),
    )


def load_json_path(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SourceError(f"JSON file is not valid: {path}") from exc
    if not isinstance(payload, dict):
        raise SourceError(f"JSON file must be an object: {path}")
    return payload
