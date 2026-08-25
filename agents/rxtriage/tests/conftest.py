from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rxtriage.catalog import ServiceCatalog

os.environ.setdefault("LITELLM_TELEMETRY", "False")

_LLM_KEY_ENVS = (
    "XAI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AZURE_API_KEY",
    "LITELLM_API_KEY",
    "RXTRIAGE_MODEL",
    "RXTRIAGE_RXSAFETY",
)


@pytest.fixture(autouse=True)
def _no_network_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip provider keys so tests never call a live LLM."""
    for name in _LLM_KEY_ENVS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def catalog() -> ServiceCatalog:
    return ServiceCatalog.load()


@pytest.fixture
def tmp_catalog(tmp_path: Path) -> Path:
    payload = {
        "version": "test",
        "low_confidence_threshold": 0.7,
        "services": [
            {
                "id": "im_injection",
                "name": "IM injection",
                "implied_service": "injection",
                "routes": ["im"],
                "home_deliverable": True,
                "requires_nurse": True,
                "requires_doctor_signoff": False,
                "risk_class": "low",
                "medication_names": [],
                "constraints": ["Nurse visit"],
            },
            {
                "id": "iv_infusion",
                "name": "IV infusion",
                "implied_service": "infusion",
                "routes": ["iv"],
                "home_deliverable": True,
                "requires_nurse": True,
                "requires_doctor_signoff": True,
                "risk_class": "high",
                "medication_names": [],
                "constraints": ["IV infusion needs a nurse plus prior doctor sign-off"],
            },
            {
                "id": "lab_draw",
                "name": "Lab draw",
                "implied_service": "lab_draw",
                "routes": [],
                "home_deliverable": True,
                "requires_nurse": True,
                "requires_doctor_signoff": False,
                "risk_class": "low",
                "medication_names": [],
                "constraints": [],
            },
            {
                "id": "oral_med_dropoff",
                "name": "Oral drop-off",
                "implied_service": "none",
                "routes": ["oral"],
                "home_deliverable": True,
                "requires_nurse": False,
                "requires_doctor_signoff": False,
                "risk_class": "low",
                "medication_names": [],
                "constraints": [],
            },
            {
                "id": "chemo_infusion",
                "name": "Chemo",
                "implied_service": "infusion",
                "routes": ["iv"],
                "home_deliverable": False,
                "requires_nurse": True,
                "requires_doctor_signoff": True,
                "risk_class": "high",
                "medication_names": ["cisplatin"],
                "constraints": ["Refer to an infusion center"],
            },
        ],
        "known_medications": [
            {"name": "ceftriaxone", "aliases": ["rocephin"], "risk_class": "low"},
            {"name": "amoxicillin", "aliases": [], "risk_class": "low"},
            {"name": "normal saline", "aliases": ["ns"], "risk_class": "low"},
            {"name": "vancomycin", "aliases": [], "risk_class": "high"},
            {"name": "oxycodone", "aliases": [], "risk_class": "controlled"},
            {"name": "cisplatin", "aliases": [], "risk_class": "high"},
            {"name": "enoxaparin", "aliases": ["lovenox"], "risk_class": "high"},
        ],
    }
    path = tmp_path / "service_catalog.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path
