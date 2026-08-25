"""Mocked LLM transport: timeouts, HTTP errors, Anthropic fallbacks. No network."""

from __future__ import annotations

import json
from types import SimpleNamespace

from carenote.agent import DEFAULT_XAI_MODEL, detect_model, draft, run
from carenote.structure import structure_visit

from tests.conftest import make_visit


def _fake_response(content, finish_reason="stop", refusal=None, choices=None):
    if choices is not None:
        return SimpleNamespace(choices=choices)
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


def _llm_json(**overrides) -> str:
    payload = {
        "what_was_done": "RN completed the scheduled injection. Draft only.",
        "observations": "Site was clean. Caregiver present.",
        "follow_up_items": ["Clinician to confirm next injection date."],
        "check_in_message": (
            "Hello, this is a check-in after today's visit. "
            "Reply if anything feels different."
        ),
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_anthropic_no_key_stays_template(monkeypatch, tmp_path):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CARENOTE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert detect_model() is None
    assert detect_model("anthropic/claude-3-5-sonnet-latest") is None
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"
    assert record.model is None
    assert record.status == "unsigned"


def test_anthropic_key_selects_claude_and_drafts(monkeypatch, tmp_path):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CARENOTE_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")
    assert detect_model() == "anthropic/claude-3-5-sonnet-latest"

    def fake_llm(model, messages):
        assert model == "anthropic/claude-3-5-sonnet-latest"
        return _fake_response(_llm_json(what_was_done="Anthropic draft of the visit."))

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "llm"
    assert record.model == "anthropic/claude-3-5-sonnet-latest"
    assert record.what_was_done == "Anthropic draft of the visit."
    assert record.status == "unsigned"


def test_anthropic_malformed_response_falls_back(monkeypatch, tmp_path):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def fake_llm(model, messages):
        return _fake_response("not json at all {broken")

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"
    assert record.model == "anthropic/claude-3-5-sonnet-latest"


def test_anthropic_refusal_stop_reason(monkeypatch, tmp_path):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def fake_llm(model, messages):
        return _fake_response("I cannot help with that.", finish_reason="refusal")

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "refused"
    assert record.model == "anthropic/claude-3-5-sonnet-latest"
    assert record.follow_up.source == "refused"


def test_timeout_connection_and_http_errors_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    cases = [
        TimeoutError("timed out"),
        ConnectionError("connection reset"),
        OSError("network unreachable"),
        RuntimeError("HTTP 429 too many requests"),
        RuntimeError("HTTP 500 internal server error"),
        RuntimeError("HTTP 400 bad request"),
        RuntimeError("HTTP 503 service unavailable"),
    ]
    for exc in cases:
        def boom(model, messages, _exc=exc):
            raise _exc

        monkeypatch.setattr("carenote.agent._call_llm", boom)
        record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
        assert record.draft_source == "template"
        assert record.model == DEFAULT_XAI_MODEL
        assert record.status == "unsigned"


def test_empty_and_partial_llm_responses_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def empty_response(model, messages):
        return _fake_response(None, finish_reason="stop")

    monkeypatch.setattr("carenote.agent._call_llm", empty_response)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"

    def no_choices(model, messages):
        return SimpleNamespace(choices=[])

    monkeypatch.setattr("carenote.agent._call_llm", no_choices)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "b.jsonl")
    assert record.draft_source == "template"

    def truncated(model, messages):
        return _fake_response('{"what_was_done": "half the object', finish_reason="length")

    monkeypatch.setattr("carenote.agent._call_llm", truncated)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "c.jsonl")
    assert record.draft_source == "template"

    def empty_string(model, messages):
        return _fake_response("", finish_reason="stop")

    monkeypatch.setattr("carenote.agent._call_llm", empty_string)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "d.jsonl")
    assert record.draft_source == "template"


def test_content_filter_and_message_refusal_on_anthropic(monkeypatch, tmp_path):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")

    def filtered(model, messages):
        return _fake_response("blocked", finish_reason="content_filter")

    monkeypatch.setattr("carenote.agent._call_llm", filtered)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "refused"

    def refused_field(model, messages):
        return _fake_response(" ", finish_reason="stop", refusal="policy refusal")

    monkeypatch.setattr("carenote.agent._call_llm", refused_field)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "b.jsonl")
    assert record.draft_source == "refused"


def test_wrong_schema_types_from_model(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def list_payload(model, messages):
        return _fake_response("[1, 2, 3]")

    monkeypatch.setattr("carenote.agent._call_llm", list_payload)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"

    def numeric_fields(model, messages):
        return _fake_response(
            json.dumps(
                {
                    "what_was_done": 12,
                    "observations": None,
                    "follow_up_items": {"a": 1},
                    "check_in_message": False,
                }
            )
        )

    monkeypatch.setattr("carenote.agent._call_llm", numeric_fields)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "b.jsonl")
    assert record.draft_source == "template"


def test_call_llm_timeout_via_litellm_completion(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def boom(**kwargs):
        raise TimeoutError("liteLLM timeout")

    import litellm

    monkeypatch.setattr(litellm, "completion", boom)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"
    assert record.model == DEFAULT_XAI_MODEL


def test_draft_direct_with_http_error(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def boom(model, messages):
        raise ConnectionError("HTTP 502 bad gateway")

    monkeypatch.setattr("carenote.agent._call_llm", boom)
    parts = draft(structure_visit(make_visit()), use_llm=True)
    assert parts.source == "template"
    assert parts.model == DEFAULT_XAI_MODEL
    assert "model call failed" in parts.reason
