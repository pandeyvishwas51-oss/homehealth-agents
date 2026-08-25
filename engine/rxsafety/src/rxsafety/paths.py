"""Package paths for fixtures, golden files, and the local data dir."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
FIXTURES_DIR = PACKAGE_ROOT / "fixtures"
GOLDEN_DIR = PACKAGE_ROOT / "golden"
WEB_DIR = PACKAGE_ROOT / "web"

DEFAULT_DATA_DIR = Path.home() / ".rxsafety"


def data_dir(override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    env = os.environ.get("RXSAFETY_DATA_DIR", "").strip()
    if env:
        return Path(env)
    return DEFAULT_DATA_DIR


def fixture_path(source: str, identifier: str) -> Path:
    return FIXTURES_DIR / source / f"{_slug(identifier)}.json"


def variant_path(name: str) -> Path:
    return FIXTURES_DIR / "variants" / name


def _slug(identifier: str) -> str:
    return identifier.strip().lower().replace(" ", "_")
