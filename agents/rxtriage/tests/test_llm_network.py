from __future__ import annotations

import json
from pathlib import Path

import pytest

from rxtriage.extract import (
    ExtractError,
    api_key_available,
    extract_prescription,
    _build_messages,
)
from rxtriage.models import ImpliedService, Route
from tests.helpers import llm_response


def _enable_xai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "sk-test-dummy-not-real")
    monkeypatch.setenv("RXTRIAGE_MODEL", "xai/grok-4.6")


def _enable_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy-not-real")
    monkeypatch.setenv("RXTRIAGE_MODEL", "anthropic/claude-sonnet-4-5")


def test_no_key_fallback_stays_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    assert api_key_available() is False
    called = {"n": 0}

    def boom(**kwargs):
        called["n"] += 1
        raise AssertionError("LLM must not be called without a key")

    monkeypatch.setattr("rxtriage.extract._llm_completion", boom)
    result = extract_prescription("Ceftriaxone 1 g IM once daily", known_names=["ceftriaxone"])
    assert called["n"] == 0
    assert result.model_used == "offline-demo"
    assert result.degraded is True
    assert result.refusal is False


def test_whitespace_only_key_is_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XAI_API_KEY", "   ")
    monkeypatch.setenv("RXTRIAGE_MODEL", "xai/grok-4.6")
    assert api_key_available() is False


def test_anthropic_key_does_not_enable_xai_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-dummy-not-real")
    monkeypatch.setenv("RXTRIAGE_MODEL", "xai/grok-4.6")
    assert api_key_available() is False


def test_anthropic_model_with_key_uses_mock_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_anthropic(monkeypatch)
    assert api_key_available() is True

    def fake(**kwargs):
        assert kwargs["model"] == "anthropic/claude-sonnet-4-5"
        body = json.dumps(
            {
                "items": [
                    {
                        "medication_name": "amoxicillin",
                        "route": "oral",
                        "implied_service": "none",
                        "confidence": 0.91,
                    }
                ]
            }
        )
        return llm_response(body)

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    result = extract_prescription("Amoxicillin 500 mg PO twice daily")
    assert result.model_used == "anthropic/claude-sonnet-4-5"
    assert result.degraded is False
    assert result.items[0].medication_name == "amoxicillin"


def test_anthropic_refusal_stop_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_anthropic(monkeypatch)

    def fake(**kwargs):
        return llm_response("", finish_reason="refusal", refusal="I will not read this.")

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    result = extract_prescription("smudged rx")
    assert result.refusal is True
    assert result.degraded is True
    assert result.items[0].medication_name == "unknown"
    assert result.items[0].confidence <= 0.3


def test_malformed_model_response_empty_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_xai(monkeypatch)

    def fake(**kwargs):
        return llm_response(choices=[])

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    result = extract_prescription("Ceftriaxone 1 g IM")
    assert result.degraded is True
    assert result.refusal is False
    assert result.items[0].medication_name == "unknown"
    assert "no choices" in (result.items[0].notes or "").lower()


def test_malformed_model_response_missing_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_xai(monkeypatch)

    def fake(**kwargs):
        return llm_response(message=None, content="")

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    result = extract_prescription("Ceftriaxone 1 g IM")
    assert result.degraded is True
    assert result.refusal is True
    assert result.items[0].medication_name == "unknown"


def test_malformed_truncated_json_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_xai(monkeypatch)

    def fake(**kwargs):
        return llm_response('{"items": [{"medication_name": "ceftriaxone", "confid"')

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    result = extract_prescription("Ceftriaxone 1 g IM")
    assert result.items[0].medication_name == "unknown"


def test_partial_empty_and_non_object_payloads(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_xai(monkeypatch)

    def empty(**kwargs):
        return llm_response("   ")

    monkeypatch.setattr("rxtriage.extract._llm_completion", empty)
    empty_result = extract_prescription("rx")
    assert empty_result.refusal is True

    def listed(**kwargs):
        return llm_response('[{"medication_name": "amoxicillin", "confidence": 0.8, "route": "oral"}]')

    monkeypatch.setattr("rxtriage.extract._llm_completion", listed)
    listed_result = extract_prescription("rx")
    assert listed_result.items[0].medication_name == "amoxicillin"


def test_content_list_blocks_are_joined(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_xai(monkeypatch)
    body = json.dumps(
        {
            "items": [
                {
                    "medication_name": "ceftriaxone",
                    "route": "im",
                    "implied_service": "injection",
                    "confidence": 0.9,
                }
            ]
        }
    )

    def fake(**kwargs):
        return llm_response([{"type": "text", "text": body}])

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    result = extract_prescription("Ceftriaxone 1 g IM")
    assert result.items[0].route == Route.IM
    assert result.items[0].implied_service == ImpliedService.INJECTION


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out waiting for the model"),
        ConnectionError("connection reset"),
        ConnectionResetError("peer closed"),
        OSError("network unreachable"),
        RuntimeError("HTTP 429 Too Many Requests"),
        RuntimeError("HTTP 500 Internal Server Error"),
        RuntimeError("HTTP 401 Unauthorized"),
        RuntimeError("HTTP 503 Service Unavailable"),
        ValueError("empty body from upstream"),
    ],
)
def test_llm_transport_errors_are_wrapped(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    _enable_xai(monkeypatch)

    def fake(**kwargs):
        raise exc

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    with pytest.raises(ExtractError, match="LLM extraction failed"):
        extract_prescription("Ceftriaxone 1 g IM once daily")


def test_image_path_builds_data_url_without_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "rx.gif"
    image.write_bytes(b"GIF89a" + b"\x00" * 8)
    _enable_xai(monkeypatch)
    captured: dict = {}

    def fake(**kwargs):
        captured["messages"] = kwargs["messages"]
        return llm_response(
            json.dumps(
                {
                    "items": [
                        {
                            "medication_name": "unknown",
                            "confidence": 0.2,
                            "route": "unknown",
                            "implied_service": "none",
                        }
                    ]
                }
            )
        )

    monkeypatch.setattr("rxtriage.extract._llm_completion", fake)
    result = extract_prescription(str(image))
    assert result.source_kind == "image"
    content = captured["messages"][1]["content"]
    assert isinstance(content, list)
    assert content[1]["image_url"]["url"].startswith("data:image/gif;base64,")


def test_build_messages_text_and_image() -> None:
    text_msgs = _build_messages("hello", image_bytes=None)
    assert text_msgs[1]["content"] == "hello"
    image_msgs = _build_messages("shot.png", image_bytes=b"\x89PNG")
    assert image_msgs[1]["content"][1]["image_url"]["url"].startswith("data:image/png")
