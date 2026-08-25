"""Golden expectations for canary drugs. Used by health_check and repair validation."""

from __future__ import annotations

import json
from pathlib import Path

from rxsafety.models import Golden
from rxsafety.paths import GOLDEN_DIR

CANARY_DRUG = "warfarin"
CANARY_SOURCE = "openfda_label"


def golden_files() -> list[Path]:
    if not GOLDEN_DIR.is_dir():
        return []
    return sorted(GOLDEN_DIR.glob("*.json"))


def load_golden(source: str, identifier: str) -> Golden | None:
    slug = f"{source}_{identifier.strip().lower()}.json"
    path = GOLDEN_DIR / slug
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Golden file must be an object: {path}")
    return Golden.from_dict(data)


def load_all_goldens() -> list[Golden]:
    out: list[Golden] = []
    for path in golden_files():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            out.append(Golden.from_dict(data))
    return out


def canary_golden() -> Golden:
    golden = load_golden(CANARY_SOURCE, CANARY_DRUG)
    if golden is None:
        raise FileNotFoundError("Missing warfarin openFDA label golden expectations.")
    return golden
