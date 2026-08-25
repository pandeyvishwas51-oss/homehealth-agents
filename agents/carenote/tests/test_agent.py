"""Draft layer: template fallback and mocked LiteLLM. No network."""

from __future__ import annotations

from types import SimpleNamespace

from carenote.agent import (
    DEFAULT_XAI_MODEL,
    _message_content,
    contains_forbidden_clinical,
    detect_model,
    draft,
    extract_json_object,
    flag_follow_up_items,
    run,
    template_check_in,
    template_draft,
)
from carenote.structure import structure_visit

from tests.conftest import make_visit, make_vitals


def test_detect_model_none_without_keys(monkeypatch):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CARENOTE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert detect_model() is None
    assert detect_model("xai/grok-4.6") is None


def test_detect_model_prefers_xai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CARENOTE_MODEL", raising=False)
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
    monkeypatch.setenv("CARENOTE_MODEL", "xai/grok-4.6")
    assert detect_model() == "xai/grok-4.6"


def test_template_includes_unsigned_and_no_diagnosis():
    structured = structure_visit(make_visit())
    parts = template_draft(structured)
    assert "draft" in parts.what_was_done.lower()
    assert "no diagnosis" in parts.what_was_done.lower()
    assert "Provider notes" in parts.observations
    assert "draft until a clinician reviews" in parts.check_in_draft
    assert parts.source == "template"
    assert parts.follow_up.needed is False


def test_template_check_in_uses_patient_label():
    text = template_check_in(make_visit())
    assert "Patient-Z00" in text
    assert "injection" in text
    assert "emergency" in text.lower()


def test_template_mentions_parsed_and_optional_fields():
    visit = make_visit(
        service="wound_care",
        medications=[],
        wound_site="left heel",
        specimens=["wound culture"],
        vitals=None,
        notes="Temp 98.6 F HR 76 BP 120/80. Dressing changed.",
        follow_up_hint="Recheck in 3 days",
    )
    parts = template_draft(structure_visit(visit))
    assert "left heel" in parts.what_was_done
    assert "wound culture" in parts.what_was_done
    assert "parsed from the visit notes" in parts.what_was_done.lower()
    assert any("3 days" in item for item in parts.follow_up.items)


def test_flag_follow_up_unknown_code():
    from carenote.models import ReviewFlag
    from carenote.structure import StructuredVisit

    visit = make_visit()
    structured = StructuredVisit(
        visit=visit,
        vitals=visit.vitals,
        flags=[
            ReviewFlag(
                code="other",
                field="notes",
                message="custom flag text",
            )
        ],
    )
    items = flag_follow_up_items(structured)
    assert items == ["custom flag text"]


def test_explain_without_key_is_template(monkeypatch, tmp_path):
    for name in ("XAI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"
    assert record.model is None
    assert record.status == "unsigned"


def _fake_response(content, finish_reason="stop", refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    choice = SimpleNamespace(finish_reason=finish_reason, message=message)
    return SimpleNamespace(choices=[choice])


def _llm_json(**overrides) -> str:
    payload = {
        "what_was_done": "RN gave the scheduled injection. Draft only.",
        "observations": "Site was clean. Caregiver present.",
        "follow_up_items": ["Clinician to confirm next injection date."],
        "check_in_message": "Hello, this is a check-in after today's visit. Reply if anything feels different.",
    }
    payload.update(overrides)
    import json

    return json.dumps(payload)


def test_llm_draft_used(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        assert "Do not state a diagnosis" in messages[0]["content"]
        return _fake_response(_llm_json())

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "llm"
    assert record.model == DEFAULT_XAI_MODEL
    assert record.what_was_done.startswith("RN gave")
    assert record.status == "unsigned"
    assert record.clinician_signoff_required is True
    assert any("next injection" in item for item in record.follow_up.items)


def test_llm_json_fence_and_prose(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        body = _llm_json(what_was_done="Fenced draft of the visit.")
        return _fake_response("Here you go:\n```json\n" + body + "\n```")

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "llm"
    assert record.what_was_done == "Fenced draft of the visit."


def test_llm_exception_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def boom(model, messages):
        raise RuntimeError("network down")

    monkeypatch.setattr("carenote.agent._call_llm", boom)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"
    assert record.model == DEFAULT_XAI_MODEL


def test_refusal_finish_reason_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("nope", finish_reason="content_filter")

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "refused"


def test_message_refusal_field_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(" ", finish_reason="stop", refusal="I cannot help with that.")

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "refused"


def test_empty_llm_content_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("  ", finish_reason="stop")

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"


def test_non_json_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response("just a paragraph, no object")

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"


def test_forbidden_clinical_language_degrades(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(
            _llm_json(what_was_done="You have hypertension. I prescribe a new dose.")
        )

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"
    assert "hypertension" not in record.what_was_done.lower()


def test_missing_json_keys_degrade(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response('{"what_was_done": "only this"}')

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"


def test_blank_llm_fields_degrade(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(
            _llm_json(what_was_done=" ", observations="ok", check_in_message="ok")
        )

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"


def test_blank_observations_and_check_in_degrade(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_obs(model, messages):
        return _fake_response(_llm_json(observations=" "))

    monkeypatch.setattr("carenote.agent._call_llm", fake_obs)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"

    def fake_check(model, messages):
        return _fake_response(_llm_json(check_in_message=" "))

    monkeypatch.setattr("carenote.agent._call_llm", fake_check)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "template"


def test_template_without_vitals_or_meds(tmp_path):
    visit = make_visit(
        visit_at=None,
        vitals=None,
        medications=[],
        notes="Gave the injection. Vitals not taken.",
    )
    record = run(visit, use_llm=False, audit_path=tmp_path / "a.jsonl")
    assert "Vitals recorded" not in record.what_was_done
    assert "unspecified time" in record.what_was_done
    assert "medications" in " ".join(record.follow_up.items)


def test_llm_duplicate_and_blank_follow_up_items(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(
            _llm_json(
                follow_up_items=[
                    "Fill required field before sign-off: medications.",
                    "  ",
                    "Call the clinic.",
                    "Call the clinic.",
                ]
            )
        )

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    visit = make_visit(medications=[], notes="Injection given. Med name not listed.")
    record = run(visit, use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "llm"
    assert record.follow_up.items.count("Call the clinic.") == 1


def test_summary_includes_model_name(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(_llm_json())

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    text = record.to_summary()
    assert DEFAULT_XAI_MODEL in text
    assert "Draft source: llm" in text


def test_non_list_follow_up_items_still_drafts(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(_llm_json(follow_up_items="call the clinic"))

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "llm"


def test_use_llm_false_skips_even_with_key(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")
    called = {"n": 0}

    def fake_llm(model, messages):
        called["n"] += 1
        return _fake_response(_llm_json())

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    record = run(make_visit(), use_llm=False, audit_path=tmp_path / "a.jsonl")
    assert called["n"] == 0
    assert record.draft_source == "template"


def test_call_llm_uses_litellm(monkeypatch):
    import litellm

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: SimpleNamespace(ok=True, kwargs=kwargs),
    )
    from carenote.agent import _call_llm

    result = _call_llm("xai/grok-4.6", [{"role": "user", "content": "hi"}])
    assert result.ok is True
    assert result.kwargs["model"] == "xai/grok-4.6"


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
    ignored = _message_content(_fake_response([{"no": "text"}]))
    assert ignored[0] is None


def test_extract_json_object_shapes():
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object("[1, 2]") is None
    assert extract_json_object("nope {not json") is None
    assert extract_json_object("prefix {not: json} suffix") is None
    assert extract_json_object('prefix {"a": 2} suffix') == {"a": 2}
    assert extract_json_object('```json\n{"a": 3}\n```') == {"a": 3}
    assert extract_json_object('```\n{"a": 4}\n```') == {"a": 4}
    assert extract_json_object("prefix {true} suffix") is None


def test_contains_forbidden_clinical():
    assert contains_forbidden_clinical("Possible diagnosis of flu") is True
    assert contains_forbidden_clinical("Site clean, no redness") is False


def test_llm_follow_up_merges_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "dummy-xai-key")

    def fake_llm(model, messages):
        return _fake_response(
            _llm_json(follow_up_items=["Call the clinic if the dressing loosens.", 12])
        )

    monkeypatch.setattr("carenote.agent._call_llm", fake_llm)
    visit = make_visit(
        service="wound_care",
        medications=[],
        wound_site=None,
        vitals=make_vitals(),
        notes="Dressing change. Site not listed.",
    )
    record = run(visit, use_llm=True, audit_path=tmp_path / "a.jsonl")
    assert record.draft_source == "llm"
    assert any("wound_site" in item for item in record.follow_up.items)
    assert any("dressing loosens" in item for item in record.follow_up.items)


def test_draft_direct_without_run():
    parts = draft(structure_visit(make_visit()), use_llm=False)
    assert parts.source == "template"
