"""Mocked LLM failures: timeouts, HTTP errors, malformed bodies. No network."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dispatch.agent import (
    DEFAULT_XAI_MODEL,
    _message_content,
    detect_model,
    explain,
    run,
)
from dispatch.matching import match_request
from tests.conftest import cred, make_provider, make_request


def _clear_keys(monkeypatch):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DISPATCH_MODEL"):
        monkeypatch.delenv(name, raising=False)


def _ns(content, finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


def test_whitespace_keys_are_treated_as_missing(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", "   ")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "\t")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert detect_model() is None
    assert detect_model("   ") is None


def test_blank_explicit_model_falls_through_to_default(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    assert detect_model("   ") == DEFAULT_XAI_MODEL
    monkeypatch.setenv("DISPATCH_MODEL", "  ")
    assert detect_model(None) == DEFAULT_XAI_MODEL


def test_anthropic_default_when_only_anthropic_key(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")
    assert detect_model() == "anthropic/claude-3-5-sonnet-latest"


def test_no_key_fallback_even_if_use_llm_true(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.explanation_source == "rules"
    assert plan.model is None
    assert "confirm" in plan.explanation.lower()


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out"),
        ConnectionError("connection reset"),
        ConnectionRefusedError("refused"),
        OSError("network unreachable"),
        RuntimeError("HTTP 429 too many requests"),
        RuntimeError("HTTP 500 internal server error"),
        RuntimeError("HTTP 401 unauthorized"),
        RuntimeError("HTTP 404 not found"),
        ValueError("partial response"),
    ],
)
def test_llm_transport_errors_fall_back_to_rules(monkeypatch, tmp_path, exc):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def boom(model, messages):
        raise exc

    monkeypatch.setattr("dispatch.agent._call_llm", boom)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.explanation_source == "rules"
    assert plan.model == DEFAULT_XAI_MODEL
    assert plan.needs_ops_confirmation is True


def test_empty_response_body_falls_back(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def empty(model, messages):
        return SimpleNamespace(choices=[])

    monkeypatch.setattr("dispatch.agent._call_llm", empty)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.explanation_source == "rules"
    assert plan.model == "anthropic/claude-3-5-sonnet-latest"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "not-an-object",
        {},
        {"choices": None},
        {"choices": "x"},
        {"choices": {}},
        SimpleNamespace(choices=[None]),
        SimpleNamespace(choices=[0]),
        SimpleNamespace(choices=[SimpleNamespace()]),
    ],
)
def test_malformed_model_response_falls_back(monkeypatch, tmp_path, payload):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def fake(model, messages):
        return payload

    monkeypatch.setattr("dispatch.agent._call_llm", fake)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.explanation_source == "rules"
    assert "confirm" in plan.explanation.lower()


def test_dict_shaped_llm_response_is_read(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def fake(model, messages):
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "Send the local RN. Ops must confirm."},
                }
            ]
        }

    monkeypatch.setattr("dispatch.agent._call_llm", fake)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.explanation_source == "llm"
    assert plan.explanation.startswith("Send the local RN")


def test_refusal_stop_reason_on_anthropic(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def fake(model, messages):
        return _ns("I will not help with that.", finish_reason="refusal")

    monkeypatch.setattr("dispatch.agent._call_llm", fake)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.explanation_source == "refused"
    assert plan.model == "anthropic/claude-3-5-sonnet-latest"


def test_content_filter_and_refusal_field(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake(model, messages):
        return _ns(None, finish_reason="content_filter", refusal="blocked")

    monkeypatch.setattr("dispatch.agent._call_llm", fake)
    text, source, model = explain(
        make_request(), match_request(make_request(), [make_provider()]), use_llm=True
    )
    assert source == "refused"
    assert model == DEFAULT_XAI_MODEL
    assert "confirm" in text.lower()


def test_choices_set_is_malformed():
    text, reason, refusal = _message_content(SimpleNamespace(choices={"nope"}))
    assert text is None
    assert reason == "malformed"
    assert refusal is None


def test_partial_list_content_and_empty_choices():
    text, reason, refusal = _message_content(
        _ns([{"text": "Hello"}, {"type": "ignore"}, None, "!"])
    )
    assert text == "Hello!"
    assert reason == "stop"
    assert refusal is None
    text, reason, refusal = _message_content(None)
    assert text is None
    assert reason == "empty"
    text, reason, refusal = _message_content({"choices": [{"message": None}]})
    assert text is None


def test_explain_timeout_keeps_rule_text(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    request = make_request()
    match = match_request(request, [make_provider(id="prov-a", name="Ann")])

    def boom(model, messages):
        raise TimeoutError("deadline")

    monkeypatch.setattr("dispatch.agent._call_llm", boom)
    text, source, model = explain(request, match, use_llm=True)
    assert source == "rules"
    assert "Ann" in text
    assert model == DEFAULT_XAI_MODEL


def test_team_prompt_survives_malformed_then_rules(monkeypatch, tmp_path):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")
    nurse = make_provider(id="n", name="Nurse")
    tech = make_provider(
        id="x",
        name="Tech",
        skills=["xray"],
        credentials=[cred("xray_license")],
    )

    def fake(model, messages):
        return {"broken": True}

    monkeypatch.setattr("dispatch.agent._call_llm", fake)
    plan = run(
        make_request(services=["injection", "x-ray"]),
        [nurse, tech],
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert len(plan.recommended) == 2
    assert plan.explanation_source == "rules"
    assert plan.needs_ops_confirmation is True
