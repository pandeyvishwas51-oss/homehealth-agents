from __future__ import annotations

import os
from pathlib import Path

import pytest

from rxsafety.api import reset_engine
from rxsafety.engine import SafetyEngine
from rxsafety.store import KnowledgeStore

os.environ.setdefault("LITELLM_TELEMETRY", "False")

_LLM_KEY_ENVS = (
    "XAI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AZURE_API_KEY",
    "LITELLM_API_KEY",
    "RXSAFETY_MODEL",
    "RXSAFETY_LIVE",
)


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in _LLM_KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    data = tmp_path / "data"
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv("RXSAFETY_DATA_DIR", str(data))
    monkeypatch.setenv("RXSAFETY_AUDIT_LOG", str(audit))
    reset_engine()
    return data


@pytest.fixture
def engine(tmp_path: Path) -> SafetyEngine:
    return SafetyEngine(live=False, data_dir=tmp_path / "store", audit_log=tmp_path / "audit.jsonl")


@pytest.fixture
def store(tmp_path: Path) -> KnowledgeStore:
    return KnowledgeStore(tmp_path / "store")
