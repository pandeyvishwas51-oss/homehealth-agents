from pathlib import Path
from types import SimpleNamespace

import pytest

from grow.agent import (
    ConsentError,
    LlmResult,
    attach_drafts,
    call_llm,
    draft_is_safe,
    draft_message,
    generate_plan,
    has_llm_credentials,
    make_template_draft,
    resolve_model,
    template_body,
    _extract_llm_result,
)
from grow.models import DraftedMessage, OutreachKind, Segment
from grow.segmenting import build_plan, classify
from helpers import make_patient


def test_has_llm_credentials_reads_known_keys() -> None:
    assert has_llm_credentials({}) is False
    assert has_llm_credentials({"OPENAI_API_KEY": "sk-test-dummy"}) is True
    assert has_llm_credentials({"XAI_API_KEY": "xai-test-dummy"}) is True
    assert has_llm_credentials({"XAI_API_KEY": "xai-test-dummy", "GROW_FORCE_TEMPLATES": "1"}) is False
    assert has_llm_credentials({"XAI_API_KEY": "   "}) is False


def test_resolve_model_defaults_to_xai() -> None:
    assert resolve_model({}) == "xai/grok-4.6"
    assert resolve_model({"GROW_LLM_MODEL": "gpt-4o-mini"}) == "gpt-4o-mini"
    assert resolve_model({"GROW_LLM_MODEL": "  "}) == "xai/grok-4.6"


def test_template_bodies_are_plain_and_non_pushy(config) -> None:
    lapsing = make_patient("P-L", days=40, visits=5, area="Northgate")
    churned = make_patient("P-C", days=120, visits=5, area="Harbourview")
    referral = make_patient("P-R", days=5, visits=8, area="Westfield", satisfaction=4.7)
    lapse_text = template_body(OutreachKind.REACTIVATION, Segment.LAPSING, lapsing)
    churn_text = template_body(OutreachKind.REACTIVATION, Segment.CHURNED, churned)
    refer_text = template_body(OutreachKind.REFERRAL, Segment.ACTIVE, referral)
    assert "Northgate" in lapse_text
    assert "a little while" in lapse_text
    assert "Harbourview" in churn_text
    assert "no obligation" in churn_text.lower() or "no need to reply" in churn_text.lower()
    assert "Only if it feels right" in refer_text
    assert "guaranteed" not in lapse_text.lower()


def test_draft_message_without_llm_uses_template(config) -> None:
    patient = make_patient("P-L", days=40, visits=8)
    draft = draft_message(
        patient, OutreachKind.REACTIVATION, config, use_llm=False
    )
    assert draft.source == "template"
    assert draft.patient_id == "P-L"
    assert draft.reason == "no_llm_key_or_disabled"


def test_draft_message_rejects_opted_out(config) -> None:
    patient = make_patient("P-NO", days=40, visits=8, opted_in=False)
    with pytest.raises(ConsentError, match="opted_in is false"):
        draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=False)


def test_extract_llm_result_handles_refusal_empty_and_filter() -> None:
    empty = _extract_llm_result(SimpleNamespace(choices=[]), "xai/grok-4.6")
    assert empty.text is None and empty.stop_reason == "empty"

    refused = _extract_llm_result(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=None, refusal="I cannot do that"),
                )
            ]
        ),
        "xai/grok-4.6",
    )
    assert refused.stop_reason == "refusal"
    assert refused.text is None

    filtered = _extract_llm_result(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="content_filter",
                    message=SimpleNamespace(content="nope", refusal=None),
                )
            ]
        ),
        "xai/grok-4.6",
    )
    assert filtered.stop_reason == "content_filter"
    assert filtered.text is None

    blank = _extract_llm_result(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="  ", refusal=None),
                )
            ]
        ),
        "xai/grok-4.6",
    )
    assert blank.text is None

    ok = _extract_llm_result(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=" Hello from Meadowview Home Care. ", refusal=None),
                )
            ]
        ),
        "xai/grok-4.6",
    )
    assert ok.text == "Hello from Meadowview Home Care."
    assert ok.stop_reason == "stop"


def test_call_llm_uses_injected_completion(monkeypatch, config) -> None:
    patient = make_patient("P-L", days=40, visits=8)

    def fake_completion(model, messages, timeout=30):
        assert model == "xai/grok-4.6"
        assert messages[0]["role"] == "system"
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content="Hello from Meadowview Home Care. Reply if you want to book again.",
                        refusal=None,
                    ),
                )
            ]
        )

    monkeypatch.setattr("grow.agent._completion", fake_completion)
    result = call_llm(OutreachKind.REACTIVATION, Segment.LAPSING, patient, "xai/grok-4.6")
    assert result.text is not None
    assert "book again" in result.text


def test_draft_message_uses_llm_text(monkeypatch, config) -> None:
    patient = make_patient("P-L", days=40, visits=8)
    monkeypatch.setattr(
        "grow.agent.call_llm",
        lambda kind, segment, patient, model: LlmResult(
            text="Hello from Meadowview Home Care in Northgate. Reply if you want care again.",
            stop_reason="stop",
            model=model,
        ),
    )
    draft = draft_message(
        patient, OutreachKind.REACTIVATION, config, use_llm=True, model="xai/grok-4.6"
    )
    assert draft.source == "llm"
    assert draft.reason == "llm"
    assert "Northgate" in draft.body or "Meadowview Home Care" in draft.body


def test_draft_message_falls_back_on_refusal(monkeypatch, config) -> None:
    patient = make_patient("P-L", days=40, visits=8)
    monkeypatch.setattr(
        "grow.agent.call_llm",
        lambda *args, **kwargs: LlmResult(text=None, stop_reason="refusal", model="xai/grok-4.6"),
    )
    draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert draft.source == "template"
    assert draft.reason == "llm_refusal_or_empty"
    assert draft.stop_reason == "refusal"


def test_draft_message_falls_back_on_llm_error(monkeypatch, config) -> None:
    patient = make_patient("P-L", days=40, visits=8)

    def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr("grow.agent.call_llm", boom)
    draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert draft.source == "template"
    assert draft.reason == "llm_error:RuntimeError"


def test_unsafe_llm_draft_falls_back_to_template(monkeypatch, config) -> None:
    patient = make_patient("P-L", days=40, visits=8)
    monkeypatch.setattr(
        "grow.agent.call_llm",
        lambda *args, **kwargs: LlmResult(
            text="Act now for a guaranteed cure. Limited time.",
            stop_reason="stop",
            model="xai/grok-4.6",
        ),
    )
    draft = draft_message(patient, OutreachKind.REACTIVATION, config, use_llm=True)
    assert draft.source == "template"
    assert draft.reason == "unsafe_draft_fallback"
    assert "guaranteed" not in draft.body.lower()


def test_draft_is_safe() -> None:
    assert draft_is_safe("Hello from Meadowview Home Care. Reply if you want to book.")
    assert draft_is_safe("Act now for a guaranteed cure.") is False


def test_generate_plan_drafts_only_outreach_targets(roster, config, tmp_path: Path) -> None:
    audit = tmp_path / "audit.jsonl"
    plan = generate_plan(roster, config, use_llm=False, audit_path=audit)
    drafted_ids = {row.patient_id for row in plan.drafts}
    outreach_ids = {row.patient_id for row in plan.reactivation} | {
        row.patient_id for row in plan.referrals
    }
    assert drafted_ids == outreach_ids
    assert "P-ACT-NO" not in drafted_ids
    assert "P-NEW-SAT" not in drafted_ids
    lines = audit.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(plan.drafts)
    kinds = {row.kind for row in plan.drafts}
    assert OutreachKind.REACTIVATION in kinds
    assert OutreachKind.REFERRAL in kinds


def test_attach_drafts_skips_opted_out_even_if_plan_is_wrong(config, tmp_path: Path) -> None:
    from grow.models import ReactivationTarget

    opted_out = make_patient("P-NO", days=40, visits=8, opted_in=False)
    plan = build_plan([opted_out], config)
    planted = plan.model_copy(
        update={
            "reactivation": [
                ReactivationTarget(
                    patient_id="P-NO",
                    segment=Segment.LAPSING,
                    score=0.5,
                    days_since_visit=40,
                    visit_count=8,
                    service_types=["nursing"],
                    area="Westfield",
                    reasons=["planted"],
                )
            ]
        }
    )
    result = attach_drafts(
        planted, [opted_out], config, use_llm=False, audit_path=tmp_path / "a.jsonl"
    )
    assert result.drafts == []


def test_make_template_draft_fields(config) -> None:
    patient = make_patient("P-L", days=40, visits=8)
    draft = make_template_draft(
        OutreachKind.REACTIVATION,
        classify(patient, config),
        patient,
        reason="manual",
    )
    assert isinstance(draft, DraftedMessage)
    assert draft.model == "template"
    assert draft.stop_reason == "template"


def test_extract_handles_missing_finish_reason() -> None:
    result = _extract_llm_result(
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    message=SimpleNamespace(content="Hi", refusal=None),
                )
            ]
        ),
        "m",
    )
    assert result.text == "Hi"
    assert result.stop_reason == "stop"


def test_extract_handles_missing_message() -> None:
    result = _extract_llm_result(
        SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=None)]),
        "m",
    )
    assert result.text is None


def test_draft_message_use_llm_none_without_keys(monkeypatch, config) -> None:
    from grow.agent import API_KEY_ENV_VARS

    for name in API_KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GROW_FORCE_TEMPLATES", raising=False)
    patient = make_patient("P-L", days=40, visits=8)
    draft = draft_message(patient, OutreachKind.REACTIVATION, config)
    assert draft.source == "template"


def test_call_llm_referral_prompt(monkeypatch) -> None:
    patient = make_patient("P-R", days=5, visits=8, satisfaction=4.8, services=[])

    def fake_completion(model, messages, timeout=30):
        assert "referral" in messages[1]["content"].lower()
        assert "none listed" in messages[1]["content"]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content="Thanks. Share only if it feels right.", refusal=None),
                )
            ]
        )

    monkeypatch.setattr("grow.agent._completion", fake_completion)
    result = call_llm(OutreachKind.REFERRAL, Segment.ACTIVE, patient, "xai/grok-4.6")
    assert result.text is not None
