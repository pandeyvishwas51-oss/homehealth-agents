"""Explanation layer: rule-based fallback and mocked LiteLLM."""

from __future__ import annotations

from types import SimpleNamespace

from dispatch.agent import (
    DEFAULT_XAI_MODEL,
    _message_content,
    detect_model,
    explain,
    rule_based_explanation,
    run,
)
from dispatch.matching import match_request

from tests.conftest import make_provider, make_request, window


def test_detect_model_none_without_keys(monkeypatch):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DISPATCH_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert detect_model() is None
    assert detect_model("xai/grok-4.6") is None


def test_detect_model_prefers_xai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DISPATCH_MODEL", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    assert detect_model() == DEFAULT_XAI_MODEL
    assert detect_model("xai/grok-4.5") == "xai/grok-4.5"


def test_detect_model_openai_and_anthropic_and_override(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai")
    assert detect_model() == "gpt-4o-mini"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-ant")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert detect_model() == "anthropic/claude-3-5-sonnet-latest"
    monkeypatch.setenv("DISPATCH_MODEL", "xai/grok-4.6")
    assert detect_model() == "xai/grok-4.6"


def test_rule_based_includes_ops_confirm_and_instructions():
    request = make_request(special_instructions="Use the side gate.")
    match = match_request(request, [make_provider(id="prov-a", name="Ann")])
    text = rule_based_explanation(request, match)
    assert "confirm" in text.lower()
    assert "side gate" in text
    assert "Ann" in text


def test_rule_based_empty_match():
    request = make_request()
    match = match_request(request, [])
    text = rule_based_explanation(request, match)
    assert "No eligible provider" in text


def test_explain_without_key_is_rules(monkeypatch):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    request = make_request()
    match = match_request(request, [make_provider()])
    text, source, model = explain(request, match, use_llm=True)
    assert source == "rules"
    assert model is None
    assert "confirm" in text.lower()


def _fake_response(content, finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


def test_llm_explanation_used(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("Send Ann. Ops must confirm.")

    monkeypatch.setattr("dispatch.agent._call_llm", fake_llm)
    request = make_request()
    plan = run(
        request,
        [make_provider(id="prov-a", name="Ann")],
        use_llm=True,
        audit_path=tmp_path / "audit.jsonl",
    )
    assert plan.explanation_source == "llm"
    assert plan.model == DEFAULT_XAI_MODEL
    assert plan.explanation.startswith("Send Ann")
    assert plan.needs_ops_confirmation is True


def test_llm_exception_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def boom(model, messages):
        raise RuntimeError("network down")

    monkeypatch.setattr("dispatch.agent._call_llm", boom)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "audit.jsonl",
    )
    assert plan.explanation_source == "rules"
    assert plan.model == DEFAULT_XAI_MODEL


def test_refusal_finish_reason_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("nope", finish_reason="content_filter")

    monkeypatch.setattr("dispatch.agent._call_llm", fake_llm)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "audit.jsonl",
    )
    assert plan.explanation_source == "refused"


def test_message_refusal_field_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(" ", finish_reason="stop", refusal="I cannot help with that.")

    monkeypatch.setattr("dispatch.agent._call_llm", fake_llm)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "audit.jsonl",
    )
    assert plan.explanation_source == "refused"


def test_empty_llm_content_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("  ", finish_reason="stop")

    monkeypatch.setattr("dispatch.agent._call_llm", fake_llm)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=True,
        audit_path=tmp_path / "audit.jsonl",
    )
    assert plan.explanation_source == "rules"


def test_use_llm_false_skips_even_with_key(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    called = {"n": 0}

    def fake_llm(model, messages):
        called["n"] += 1
        return _fake_response("should not run")

    monkeypatch.setattr("dispatch.agent._call_llm", fake_llm)
    plan = run(
        make_request(),
        [make_provider()],
        use_llm=False,
        audit_path=tmp_path / "audit.jsonl",
    )
    assert called["n"] == 0
    assert plan.explanation_source == "rules"


def test_call_llm_uses_litellm(monkeypatch):
    import litellm

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: SimpleNamespace(ok=True, kwargs=kwargs),
    )
    from dispatch.agent import _call_llm

    result = _call_llm("xai/grok-4.6", [{"role": "user", "content": "hi"}])
    assert result.ok is True
    assert result.kwargs["model"] == "xai/grok-4.6"


def test_llm_prompt_with_no_recommendation(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        assert "Recommended: none" in messages[1]["content"]
        return _fake_response("No eligible staff.")

    monkeypatch.setattr("dispatch.agent._call_llm", fake_llm)
    plan = run(make_request(), [], use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert plan.explanation_source == "llm"
    assert plan.recommended == []


def test_message_content_ignores_unknown_list_items():
    text, reason, refusal = _message_content(_fake_response([{"no": "text"}]))
    assert text is None
    assert reason == "stop"
    assert refusal is None


def test_message_content_variants():
    empty = SimpleNamespace(choices=[])
    assert _message_content(empty)[0] is None
    no_msg = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=None)])
    assert _message_content(no_msg)[0] is None
    listed = _fake_response([{"text": "Hello"}, " world"])
    text, reason, refusal = _message_content(listed)
    assert text == "Hello world"
    assert reason == "stop"
    assert refusal is None
    objects = _fake_response([SimpleNamespace(text="Hi")])
    assert _message_content(objects)[0] == "Hi"


def test_run_team_explanation(tmp_path, monkeypatch):
    from tests.conftest import cred

    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    nurse = make_provider(id="n", name="Nurse")
    tech = make_provider(
        id="x",
        name="Tech",
        skills=["xray"],
        credentials=[cred("xray_license")],
    )
    request = make_request(services=["injection", "x-ray"])
    plan = run(request, [nurse, tech], use_llm=False, audit_path=tmp_path / "a.jsonl")
    assert len(plan.recommended) == 2
    assert "team" in plan.explanation.lower() or "Nurse" in plan.explanation


def test_close_call_mentioned_in_rules(monkeypatch):
    request = make_request()
    match = match_request(
        request,
        [
            make_provider(id="prov-a", name="Ann"),
            make_provider(id="prov-b", name="Bea"),
        ],
    )
    text = rule_based_explanation(request, match)
    assert "Close call" in text
