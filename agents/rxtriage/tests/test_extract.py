from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rxtriage.extract import (
    ExtractError,
    api_key_available,
    extract_prescription,
    extract_text_offline,
    is_image_path,
)
from rxtriage.models import ImpliedService, Route
from tests.helpers import SAMPLES


KNOWN = [
    "ceftriaxone",
    "vancomycin",
    "oxycodone",
    "amoxicillin",
    "cisplatin",
    "zorvaxetil",
]


def test_offline_parses_easy_injection() -> None:
    text = (SAMPLES / "01_easy_injection.txt").read_text(encoding="utf-8")
    items = extract_text_offline(text, known_names=KNOWN)
    assert len(items) == 1
    assert items[0].medication_name.lower() == "ceftriaxone"
    assert items[0].route == Route.IM
    assert items[0].implied_service == ImpliedService.INJECTION
    assert items[0].confidence >= 0.8
    assert items[0].strength is not None


def test_offline_parses_iv_infusion() -> None:
    text = (SAMPLES / "02_iv_infusion.txt").read_text(encoding="utf-8")
    items = extract_text_offline(text, known_names=KNOWN)
    assert items[0].medication_name.lower() == "vancomycin"
    assert items[0].route == Route.IV
    assert items[0].implied_service == ImpliedService.INFUSION


def test_offline_parses_unreadable() -> None:
    text = (SAMPLES / "03_unreadable.txt").read_text(encoding="utf-8")
    items = extract_text_offline(text, known_names=KNOWN)
    assert items
    assert all(item.confidence < 0.7 for item in items)
    assert any(item.medication_name == "unknown" for item in items)


def test_offline_parses_controlled_and_oral_lab() -> None:
    oxy = extract_text_offline(
        (SAMPLES / "04_controlled_drug.txt").read_text(encoding="utf-8"),
        known_names=KNOWN,
    )
    mixed = extract_text_offline(
        (SAMPLES / "05_oral_and_lab.txt").read_text(encoding="utf-8"),
        known_names=KNOWN,
    )
    assert oxy[0].medication_name.lower() == "oxycodone"
    assert oxy[0].route == Route.ORAL
    names = {i.medication_name.lower() for i in mixed}
    assert "amoxicillin" in names
    assert any(i.implied_service == ImpliedService.LAB_DRAW for i in mixed)


def test_offline_parses_unknown_and_chemo() -> None:
    items = extract_text_offline(
        (SAMPLES / "06_unknown_and_chemo.txt").read_text(encoding="utf-8"),
        known_names=["cisplatin"],
    )
    names = [i.medication_name.lower() for i in items]
    assert any("zorvaxetil" in n for n in names)
    assert "cisplatin" in names
    cisplatin = next(i for i in items if i.medication_name.lower() == "cisplatin")
    assert cisplatin.implied_service == ImpliedService.INFUSION


def test_offline_iv_push_is_injection_not_infusion() -> None:
    items = extract_text_offline("Ondansetron 4 mg IV push once", known_names=["ondansetron"])
    assert items[0].route == Route.IV
    assert items[0].implied_service == ImpliedService.INJECTION


def test_extract_without_key_uses_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_API_KEY", "LITELLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert api_key_available() is False
    result = extract_prescription("Ceftriaxone 1 g IM once daily", known_names=["ceftriaxone"])
    assert result.degraded is True
    assert result.model_used == "offline-demo"
    assert result.items[0].medication_name.lower() == "ceftriaxone"


def test_image_without_key_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    image = tmp_path / "rx.jpg"
    image.write_bytes(b"\xff\xd8\xff\xd9")
    assert is_image_path(str(image)) is True
    with pytest.raises(ExtractError, match="vision"):
        extract_prescription(str(image))


def test_llm_extract_parses_json(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "items": [
            {
                "medication_name": "ceftriaxone",
                "strength": "1 g",
                "route": "im",
                "frequency": "once daily",
                "implied_service": "injection",
                "confidence": 0.93,
                "raw_span": "Ceftriaxone 1 g IM once daily",
                "notes": None,
            }
        ]
    }

    class FakeCompletion:
        @staticmethod
        def __call__(**kwargs):
            assert kwargs["model"]
            assert kwargs["messages"]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=json.dumps(payload), refusal=None),
                    )
                ]
            )

    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")
    monkeypatch.setenv("RXTRIAGE_MODEL", "xai/grok-4.6")
    monkeypatch.setattr("rxtriage.extract._llm_completion", FakeCompletion())
    result = extract_prescription("Ceftriaxone 1 g IM once daily")
    assert result.degraded is False
    assert result.model_used == "xai/grok-4.6"
    assert result.items[0].medication_name == "ceftriaxone"
    assert result.items[0].route == Route.IM


def test_llm_refusal_stop_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")

    def fake_completion(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="content_filter",
                    message=SimpleNamespace(content="", refusal="Refused to read the image."),
                )
            ]
        )

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake_completion)
    result = extract_prescription("smudged prescription")
    assert result.refusal is True
    assert result.degraded is True
    assert result.items[0].medication_name == "unknown"
    assert result.items[0].confidence <= 0.3


def test_llm_invalid_item_is_downgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")

    def fake_completion(**kwargs):
        body = json.dumps({"items": [{"medication_name": "ok", "confidence": 5}]})
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=body, refusal=None),
                )
            ]
        )

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake_completion)
    result = extract_prescription("ok")
    assert result.items[0].confidence == 0.2
    assert "schema" in (result.items[0].notes or "").lower()


def test_llm_fenced_json_and_image_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    image = tmp_path / "rx.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")

    def fake_completion(**kwargs):
        content = kwargs["messages"][1]["content"]
        assert isinstance(content, list)
        body = "```json\n" + json.dumps({"items": [{"medication_name": "amoxicillin", "route": "oral", "implied_service": "none", "confidence": 0.8}]}) + "\n```"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=body, refusal=None),
                )
            ]
        )

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake_completion)
    result = extract_prescription(str(image))
    assert result.source_kind == "image"
    assert result.items[0].medication_name == "amoxicillin"


def test_empty_offline_text_yields_unknown() -> None:
    result = extract_prescription("SYNTHETIC PRESCRIPTION\nName: nobody")
    assert result.items[0].medication_name == "unknown"
    assert result.degraded is True


def test_llm_error_is_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")

    def boom(**kwargs):
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr("rxtriage.extract._llm_completion", boom)
    with pytest.raises(ExtractError, match="LLM extraction failed"):
        extract_prescription("Ceftriaxone 1 g IM once daily")
