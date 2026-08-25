"""Messy free-text judgments: deterministic rules, optional LiteLLM, never override a safety floor."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

from rxsafety.models import (
    HOME_CARE_RANK,
    SEVERITY_RANK,
    HomeCareLevel,
    Severity,
)

DEFAULT_MODEL = "xai/grok-4.6"
LLM_KEY_ENVS = (
    "XAI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AZURE_API_KEY",
    "LITELLM_API_KEY",
)

MAJOR_MARKERS = (
    "contraindicated",
    "do not coadminister",
    "do not co-administer",
    "avoid concomitant",
    "fatal",
    "major bleeding",
    "increase bleeding",
    "life-threatening",
    "do not use with",
)
MODERATE_MARKERS = (
    "monitor",
    "caution",
    "increase the risk",
    "may increase",
    "adjust dose",
    "clinically significant",
)

MONITOR_MARKERS = (
    "inr",
    "pt/inr",
    "blood glucose",
    "serum glucose",
    "trough",
    "therapeutic drug monitoring",
    "monitor",
    "regular monitoring",
)
INFUSION_MARKERS = (
    "infusion",
    "intravenous",
    " infuse",
    "iv infusion",
)
IV_ROUTES = {"intravenous", "iv"}
INJECTION_ROUTES = {"intramuscular", "subcutaneous", "intramuscular", "im", "sq", "sc"}
NOT_HOME_MARKERS = (
    "chemotherapy",
    "cytotoxic",
    "antineoplastic",
    "radioactive",
    "must be administered in",
)
CLINICIAN_MARKERS = (
    "embryo-fetal",
    "embryo fetal",
    "fatal bleeding",
    "aplastic anemia",
    "severe adverse reactions",
    "hypersensitivity reactions",
    "anaphylaxis",
)

KNOWN_INTERACTORS = [
    ("nsaid", "NSAIDs"),
    ("ibuprofen", "ibuprofen"),
    ("aspirin", "aspirin"),
    ("naproxen", "naproxen"),
    ("amiodarone", "amiodarone"),
    ("fluconazole", "fluconazole"),
    ("metronidazole", "metronidazole"),
    ("sulfamethoxazole", "sulfamethoxazole"),
    ("trimethoprim", "trimethoprim"),
    ("ciprofloxacin", "ciprofloxacin"),
    ("erythromycin", "erythromycin"),
    ("clarithromycin", "clarithromycin"),
    ("rifampin", "rifampin"),
    ("carbamazepine", "carbamazepine"),
    ("phenytoin", "phenytoin"),
    ("st. john", "St. John's wort"),
    ("herbal", "botanical / herbal products"),
    ("antibiotic", "antibiotics"),
    ("antifungal", "antifungals"),
    ("probenecid", "probenecid"),
    ("allopurinol", "allopurinol"),
    ("warfarin", "warfarin"),
    ("heparin", "heparin"),
    ("insulin", "insulin"),
    ("beta-blocker", "beta-blockers"),
    ("thiazolidinedione", "thiazolidinediones"),
    ("glp-1", "GLP-1 receptor agonists"),
    ("fluoroquinolone", "fluoroquinolones"),
    ("anesthetic", "anesthetic agents"),
    ("aminoglycoside", "aminoglycosides"),
    ("nsaid", "NSAIDs"),
    ("alcohol", "alcohol"),
    ("nsaids", "NSAIDs"),
]


def configured_model() -> str:
    return os.environ.get("RXSAFETY_MODEL", DEFAULT_MODEL)


def _key_env_for_model(model: str) -> str:
    prefix = model.split("/", 1)[0].lower() if "/" in model else ""
    return {
        "xai": "XAI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "azure": "AZURE_API_KEY",
    }.get(prefix, "LITELLM_API_KEY")


def api_key_available() -> bool:
    model = configured_model()
    primary = os.environ.get(_key_env_for_model(model), "").strip()
    fallback = os.environ.get("LITELLM_API_KEY", "").strip()
    return bool(primary or fallback)


def _llm_completion(**kwargs: Any) -> Any:
    """Thin wrapper so tests can mock the LiteLLM layer with no network."""
    from litellm import completion

    return completion(**kwargs)


def judge_messy_fields(
    *,
    task: str,
    text: str,
    context: dict[str, Any] | None = None,
    force_offline: bool = False,
    llm_call: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """ONE model entry point. Deterministic fallback. Model never lowers a safety floor."""

    context = context or {}
    floor = _deterministic_judgment(task, text, context)
    if force_offline or not api_key_available():
        floor["degraded"] = True
        floor["model_used"] = "offline-rules"
        floor["refusal"] = False
        return floor

    caller = llm_call or _llm_completion
    try:
        response = caller(
            model=configured_model(),
            messages=_messages(task, text, context, floor),
            temperature=0,
            max_tokens=400,
            response_format={"type": "json_object"},
            drop_params=True,
        )
    except Exception as exc:
        floor["degraded"] = True
        floor["model_used"] = configured_model()
        floor["refusal"] = False
        floor["model_error"] = str(exc)
        floor["reasons"] = list(floor.get("reasons") or []) + [
            f"Model layer failed ({exc}); kept the deterministic safety floor."
        ]
        return floor

    parsed, refused, note = _parse_model_response(response)
    if refused or not parsed:
        floor["degraded"] = True
        floor["refusal"] = bool(refused)
        floor["model_used"] = configured_model()
        floor["reasons"] = list(floor.get("reasons") or []) + [
            note or "Model refused or returned no JSON; kept the deterministic safety floor."
        ]
        return floor

    merged = _merge_with_floor(task, floor, parsed)
    merged["degraded"] = False
    merged["refusal"] = False
    merged["model_used"] = configured_model()
    return merged


def _deterministic_judgment(task: str, text: str, context: dict[str, Any]) -> dict[str, Any]:
    if task == "interaction_severity":
        return _severity_from_text(text, context)
    if task == "home_care_suitability":
        return _home_care_from_text(text, context)
    if task == "interactions":
        return {"items": extract_interactions(text), "degraded": True}
    raise ValueError(f"Unknown judgment task: {task}")


def _severity_from_text(text: str, context: dict[str, Any]) -> dict[str, Any]:
    blob = text.lower()
    if any(m in blob for m in MAJOR_MARKERS):
        severity = Severity.MAJOR
        mechanism = "Label language describes a serious interaction risk."
    elif any(m in blob for m in MODERATE_MARKERS):
        severity = Severity.MODERATE
        mechanism = "Label language asks for caution or monitoring with concomitant use."
    else:
        severity = Severity.MINOR
        mechanism = "Interaction is mentioned without severe-risk language."
    partner = str(context.get("with_drug") or "other drugs")
    return {
        "severity": severity.value,
        "mechanism": mechanism,
        "with_drug": partner,
        "reasons": [mechanism],
        "confidence": 0.72,
    }


def _home_care_from_text(text: str, context: dict[str, Any]) -> dict[str, Any]:
    blob = (text or "").lower()
    route = str(context.get("route") or "").lower()
    boxed = bool(context.get("boxed_present"))
    requires_infusion = bool(context.get("requires_infusion"))
    requires_monitoring = bool(context.get("requires_monitoring"))
    reasons: list[str] = []
    level = HomeCareLevel.HOME_OK

    def raise_to(new: HomeCareLevel, reason: str) -> None:
        nonlocal level
        if HOME_CARE_RANK[new] > HOME_CARE_RANK[level]:
            level = new
        reasons.append(reason)

    if any(m in blob for m in NOT_HOME_MARKERS):
        raise_to(HomeCareLevel.NOT_HOME, "Label language points to a setting that is not the home.")
    if boxed:
        raise_to(HomeCareLevel.NURSE_SUPERVISED, "A boxed warning is present on the FDA label.")
    if any(m in blob for m in CLINICIAN_MARKERS) or (boxed and any(m in blob for m in ("fatal", "embryo", "malignancy", "death"))):
        raise_to(HomeCareLevel.CLINICIAN_ONLY, "Boxed or warning language describes severe harm.")
    route_tokens = {part.strip() for part in re.split(r"[,/|]", route) if part.strip()}
    if route_tokens & IV_ROUTES or requires_infusion or any(m in blob for m in INFUSION_MARKERS):
        raise_to(HomeCareLevel.NURSE_SUPERVISED, "Administration is intravenous or infusion.")
        if "infusion" in blob or requires_infusion:
            raise_to(HomeCareLevel.CLINICIAN_ONLY, "Infusion administration is not a self-start home dose.")
    if route_tokens & INJECTION_ROUTES:
        raise_to(HomeCareLevel.NURSE_SUPERVISED, "Parenteral administration needs a trained person.")
    if requires_monitoring or any(m in blob for m in MONITOR_MARKERS):
        raise_to(HomeCareLevel.NURSE_SUPERVISED, "The label requires laboratory or clinical monitoring.")

    if not reasons:
        reasons.append("Oral or otherwise routine administration with no boxed warning on this label.")
    return {
        "level": level.value,
        "reasons": reasons,
        "confidence": 0.84 if boxed or requires_infusion else 0.78,
    }


def extract_interactions(text: str) -> list[dict[str, Any]]:
    blob = (text or "").lower()
    if not blob.strip():
        return []
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    for needle, label in KNOWN_INTERACTORS:
        if needle in blob and label.lower() not in seen:
            seen.add(label.lower())
            window = _window_around(blob, needle)
            graded = _severity_from_text(window or blob, {"with_drug": label})
            found.append(
                {
                    "with_drug": label,
                    "severity": graded["severity"],
                    "mechanism": graded["mechanism"],
                    "confidence": 0.7,
                }
            )
    if not found and "interaction" in blob:
        graded = _severity_from_text(blob, {"with_drug": "other drugs"})
        found.append(
            {
                "with_drug": "other drugs",
                "severity": graded["severity"],
                "mechanism": graded["mechanism"],
                "confidence": 0.55,
            }
        )
    return found[:8]


def _window_around(blob: str, needle: str, radius: int = 180) -> str:
    idx = blob.find(needle)
    if idx < 0:
        return blob[:400]
    start = max(0, idx - radius)
    end = min(len(blob), idx + len(needle) + radius)
    return blob[start:end]


def _messages(task: str, text: str, context: dict[str, Any], floor: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You grade drug-label text for a home-care decision-support tool. "
        "This is not a medical device. Return JSON only. "
        "You may explain and grade. You must not recommend a less cautious "
        "home-care level or a lower interaction severity than the provided floor."
    )
    user = json.dumps(
        {
            "task": task,
            "text": text[:4000],
            "context": context,
            "deterministic_floor": {
                k: v
                for k, v in floor.items()
                if k in {"level", "severity", "reasons", "mechanism", "with_drug"}
            },
        },
        ensure_ascii=True,
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_model_response(response: Any) -> tuple[dict[str, Any] | None, bool, str]:
    choices = getattr(response, "choices", None)
    if not choices:
        return None, False, "Malformed model response: no choices."
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    message = getattr(choice, "message", None)
    refusal_text = getattr(message, "refusal", None) if message is not None else None
    content = ""
    if message is not None:
        raw = getattr(message, "content", None)
        content = raw if isinstance(raw, str) else ("" if raw is None else str(raw))
    refused = bool(refusal_text) or finish_reason in {
        "content_filter",
        "content_filter_policy",
        "refusal",
    }
    if refused:
        return None, True, str(refusal_text or finish_reason)
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None, False, "Model JSON could not be parsed."
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None, False, "Model JSON could not be parsed."
    if not isinstance(parsed, dict):
        return None, False, "Model JSON was not an object."
    return parsed, False, ""


def _merge_with_floor(task: str, floor: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
    merged = dict(floor)
    if task == "home_care_suitability":
        model_level = _coerce_level(parsed.get("level"))
        floor_level = _coerce_level(floor.get("level"))
        # Model may raise caution, never lower it.
        if HOME_CARE_RANK[model_level] > HOME_CARE_RANK[floor_level]:
            merged["level"] = model_level.value
        else:
            merged["level"] = floor_level.value
        extra = parsed.get("reasons")
        if isinstance(extra, list):
            merged["reasons"] = list(floor.get("reasons") or []) + [str(r) for r in extra if r][:4]
        explanation = parsed.get("explanation")
        if isinstance(explanation, str) and explanation.strip():
            merged["explanation"] = explanation.strip()
        return merged
    if task in {"interaction_severity", "interactions"}:
        model_sev = _coerce_severity(parsed.get("severity"))
        floor_sev = _coerce_severity(floor.get("severity"))
        if SEVERITY_RANK[model_sev] > SEVERITY_RANK[floor_sev]:
            merged["severity"] = model_sev.value
        else:
            merged["severity"] = floor_sev.value
        mechanism = parsed.get("mechanism")
        if isinstance(mechanism, str) and mechanism.strip():
            # Explanation is welcome; it does not replace the floor severity.
            merged["mechanism"] = mechanism.strip()
        return merged
    return merged


def _coerce_level(value: Any) -> HomeCareLevel:
    if isinstance(value, HomeCareLevel):
        return value
    token = str(value or "").strip().lower()
    for level in HomeCareLevel:
        if level.value == token:
            return level
    return HomeCareLevel.CLINICIAN_ONLY


def _coerce_severity(value: Any) -> Severity:
    if isinstance(value, Severity):
        return value
    token = str(value or "").strip().lower()
    for sev in Severity:
        if sev.value == token:
            return sev
    return Severity.MAJOR
