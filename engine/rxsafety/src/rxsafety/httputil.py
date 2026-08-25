"""Live vs replay HTTP. Replay is the default; live is opt-in only."""

from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from rxsafety.models import LIVE_ENV

USER_AGENT = "rxsafety/0.1 (public FDA/NIH data; no PHI; homehealth-agents)"
DEFAULT_TIMEOUT = 20


class SourceError(Exception):
    """A public source could not be read."""


def live_enabled(flag: bool | None = None) -> bool:
    if flag is True:
        return True
    if flag is False:
        return False
    return os.environ.get(LIVE_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def get_json(url: str, *, timeout: int = DEFAULT_TIMEOUT) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise SourceError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise SourceError(f"Network error fetching {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise SourceError(f"Timed out fetching {url}") from exc
    try:
        payload = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise SourceError(f"Non-JSON response from {url}") from exc
    if not isinstance(payload, dict):
        raise SourceError(f"JSON object expected from {url}")
    return payload


def quote(value: str) -> str:
    return urllib.parse.quote(value.strip())
