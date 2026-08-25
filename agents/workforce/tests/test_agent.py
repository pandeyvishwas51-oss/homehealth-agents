"""Explanation layer: template fallback and mocked LiteLLM."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

from workforce.agent import (
    DEFAULT_XAI_MODEL,
    _message_content,
    _provider_name,
    detect_model,
    explain_and_draft,
    parse_bundle,
    rule_based_credential_reminder,
    rule_based_shift_offer,
    rule_based_summary,
    run,
    template_messages,
)
from workforce.planning import plan_workforce

from tests.conftest import (
    cred,
    make_block,
    make_config,
    make_forecast,
    make_intake,
    make_provider,
    make_shift,
)


def _healthy(**overrides):
    days = [
        date(2026, 8, 10),
        date(2026, 8, 11),
        date(2026, 8, 12),
        date(2026, 8, 13),
        date(2026, 8, 17),
        date(2026, 8, 18),
        date(2026, 8, 19),
        date(2026, 8, 20),
    ]
    data = {
        "recent_shifts": [make_shift(day, hours=4) for day in days],
        "contracted_hours_per_week": 40,
    }
    data.update(overrides)
    return make_provider(**data)


def test_detect_model_none_without_keys(monkeypatch):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "WORKFORCE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert detect_model() is None
    assert detect_model("xai/grok-4.6") is None


def test_detect_model_prefers_xai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("WORKFORCE_MODEL", raising=False)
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
    monkeypatch.setenv("WORKFORCE_MODEL", "xai/grok-4.6")
    assert detect_model() == "xai/grok-4.6"


def test_rule_based_summary_includes_ops_confirm(sample_intake):
    result = plan_workforce(
        sample_intake.providers,
        sample_intake.forecast,
        sample_intake.planning_config(),
        sample_intake.proposed_shifts,
    )
    text = rule_based_summary(result)
    assert "confirm" in text.lower()
    assert "Largest gap" in text
    assert "Credential flags" in text
    assert "Wellbeing flags" in text
    assert "does not commit a roster" in text


def test_rule_based_summary_all_clear():
    result = plan_workforce(
        [_healthy()],
        make_forecast(make_block(visits=4)),
        make_config(),
    )
    text = rule_based_summary(result)
    assert "No credential or wellbeing flags" in text
    assert "Largest gap" not in text


def test_rule_based_messages_expired_and_offer(sample_intake):
    result = plan_workforce(
        sample_intake.providers,
        sample_intake.forecast,
        sample_intake.planning_config(),
        sample_intake.proposed_shifts,
    )
    reminder = rule_based_credential_reminder(result)
    offer = rule_based_shift_offer(result)
    assert reminder is not None
    assert reminder.kind.value == "credential_reminder"
    assert "expired on" in reminder.body
    assert "draft" in reminder.body.lower()
    assert offer is not None
    assert "hours short" in offer.body
    assert offer.needs_ops_confirm is True
    messages = template_messages(result)
    assert messages[0].kind.value == "credential_reminder"
    assert messages[1].kind.value == "shift_offer"


def test_rule_based_credential_expiring_wording():
    provider = _healthy(credentials=[cred("rn_license", "2026-09-10")])
    extra = _healthy(id="extra", name="Extra")
    result = plan_workforce(
        [provider, extra],
        make_forecast(make_block(visits=4)),
        make_config(),
    )
    reminder = rule_based_credential_reminder(result)
    assert reminder is not None
    assert "expires on" in reminder.body
    assert "A shift was recorded" not in reminder.body


def test_shift_offer_without_gap_uses_action_summary():
    idle = make_provider(
        id="idle",
        name="Ida",
        recent_shifts=[make_shift(date(2026, 8, 12), hours=2)],
    )
    extra = _healthy(id="extra", name="Extra")
    result = plan_workforce(
        [idle, extra],
        make_forecast(make_block(visits=1)),
        make_config(),
    )
    offer = rule_based_shift_offer(result)
    assert offer is not None
    assert "Ida" in offer.body
    assert "not a booking" in offer.body


def test_shift_offer_from_fill_gap_without_named_provider():
    busy = _healthy()
    result = plan_workforce(
        [busy],
        make_forecast(make_block(visits=16)),
        make_config(),
    )
    offer = rule_based_shift_offer(result)
    assert offer is not None
    assert offer.provider_id == "unassigned"
    assert "hours short" in offer.body


def test_no_messages_when_nothing_to_draft():
    result = plan_workforce(
        [_healthy()],
        make_forecast(make_block(visits=4)),
        make_config(),
    )
    assert template_messages(result) == []
    assert rule_based_credential_reminder(result) is None
    assert rule_based_shift_offer(result) is None


def test_provider_name_none_and_unknown():
    result = plan_workforce([_healthy()], make_forecast(), make_config())
    assert _provider_name(result, None) == "a provider"
    assert _provider_name(result, "missing") == "missing"
    assert _provider_name(result, "prov-test") == "Test Provider"


def test_parse_bundle_with_and_without_marker():
    summary, drafted = parse_bundle("SUMMARY: Hello\nDRAFT MESSAGE:\nHi there")
    assert summary == "Hello"
    assert drafted == "Hi there"
    summary, drafted = parse_bundle("Just a paragraph")
    assert summary == "Just a paragraph"
    assert drafted is None
    summary, drafted = parse_bundle("Hello\nDRAFT MESSAGE:\n")
    assert summary == "Hello"
    assert drafted is None


def test_explain_without_key_is_rules(monkeypatch, sample_intake):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    result = plan_workforce(
        sample_intake.providers,
        sample_intake.forecast,
        sample_intake.planning_config(),
        sample_intake.proposed_shifts,
    )
    text, messages, source, model = explain_and_draft(result, use_llm=True)
    assert source == "rules"
    assert model is None
    assert "confirm" in text.lower()
    assert messages


def _fake_response(content, finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


def test_llm_explanation_used(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(
            "Central is short Monday morning.\nDRAFT MESSAGE:\nPlease renew your card."
        )

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(
        make_intake(
            providers=[
                make_provider(
                    credentials=[cred("rn_license", "2026-08-01")],
                    recent_shifts=[make_shift(date(2026, 8, 20))],
                )
            ],
            forecast=make_forecast(make_block(visits=16)),
        ),
        use_llm=True,
        audit_path=tmp_path / "audit.jsonl",
    )
    assert plan.explanation_source == "llm"
    assert plan.model == DEFAULT_XAI_MODEL
    assert plan.summary.startswith("Central is short")
    assert plan.draft_messages[0].source == "llm"
    assert plan.draft_messages[0].body == "Please renew your card."
    assert plan.needs_ops_confirmation is True


def test_llm_without_draft_keeps_templates(monkeypatch, tmp_path, sample_intake):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("Plain summary only.")

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(sample_intake, use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert plan.explanation_source == "llm"
    assert plan.summary == "Plain summary only."
    assert plan.draft_messages[0].source == "rules"


def test_llm_clean_roster_no_messages(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("All covered.\nDRAFT MESSAGE:\nignored")

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(
        make_intake(providers=[_healthy()], forecast=make_forecast(make_block(visits=4))),
        use_llm=True,
        audit_path=tmp_path / "a.jsonl",
    )
    assert plan.explanation_source == "llm"
    assert plan.draft_messages == []


def test_llm_exception_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def boom(model, messages):
        raise RuntimeError("network down")

    monkeypatch.setattr("workforce.agent._call_llm", boom)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "audit.jsonl")
    assert plan.explanation_source == "rules"
    assert plan.model == DEFAULT_XAI_MODEL


def test_refusal_finish_reason_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("nope", finish_reason="content_filter")

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "audit.jsonl")
    assert plan.explanation_source == "refused"


def test_message_refusal_field_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(" ", finish_reason="stop", refusal="I cannot help with that.")

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "audit.jsonl")
    assert plan.explanation_source == "refused"


def test_empty_llm_content_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("  ", finish_reason="stop")

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "audit.jsonl")
    assert plan.explanation_source == "rules"


def test_llm_summary_empty_after_parse_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("SUMMARY:\n\nDRAFT MESSAGE:\nHi")

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(make_intake(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert plan.explanation_source == "rules"


def test_use_llm_false_skips_even_with_key(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    called = {"n": 0}

    def fake_llm(model, messages):
        called["n"] += 1
        return _fake_response("should not run")

    monkeypatch.setattr("workforce.agent._call_llm", fake_llm)
    plan = run(make_intake(), use_llm=False, audit_path=tmp_path / "audit.jsonl")
    assert called["n"] == 0
    assert plan.explanation_source == "rules"


def test_call_llm_uses_litellm(monkeypatch):
    import litellm

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: SimpleNamespace(ok=True, kwargs=kwargs),
    )
    from workforce.agent import _call_llm

    result = _call_llm("xai/grok-4.6", [{"role": "user", "content": "hi"}])
    assert result.ok is True
    assert result.kwargs["model"] == "xai/grok-4.6"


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
    none_choices = SimpleNamespace(choices=None)
    assert _message_content(none_choices)[1] == "empty"


def test_run_writes_ops_flag(tmp_path, monkeypatch):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    plan = run(make_intake(), use_llm=False, audit_path=tmp_path / "a.jsonl")
    assert plan.needs_ops_confirmation is True
    assert (tmp_path / "a.jsonl").is_file()
