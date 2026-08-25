"""Prescription extraction via LiteLLM, with an offline text fallback."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from rxtriage.audit import hash_bytes, hash_text
from rxtriage.models import ExtractResult, ImpliedService, Route, RxItem

DEFAULT_MODEL = "xai/grok-4.6"
OFFLINE_MODEL = "offline-demo"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
LLM_KEY_ENVS = (
    "XAI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AZURE_API_KEY",
    "LITELLM_API_KEY",
)

EXTRACT_INSTRUCTIONS = """You are a prescription intake parser for a home healthcare operations tool.
This is decision-support only. A licensed clinician makes every clinical call.

Extract every medication and lab order from the prescription. Return JSON only:
{
  "items": [
    {
      "medication_name": "string",
      "strength": "string or null",
      "route": "oral|iv|im|subcutaneous|unknown",
      "frequency": "string or null",
      "implied_service": "injection|infusion|lab_draw|none",
      "confidence": 0.0,
      "raw_span": "the source text you used",
      "notes": "ambiguity, illegible parts, or null"
    }
  ]
}

Rules:
- route must be one of oral, iv, im, subcutaneous, unknown.
- implied_service: IM/SQ injections -> injection; IV or infusion -> infusion; blood draw/labs -> lab_draw; tablets/capsules/oral liquids -> none.
- Treat IV as infusion unless the text clearly says IV push as a single injection.
- If handwriting is unreadable or the drug is unclear, still emit an item with medication_name "unknown", confidence at or below 0.3, and notes describing the problem.
- Do not invent a drug name you cannot see.
- confidence is 0 to 1 for how sure you are of THAT item.
"""

STRENGTH_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:mg|g|mcg|µg|ml|units|iu|meq)\b(?:\s*/\s*(?:kg|ml|hr|hour))?)",
    re.IGNORECASE,
)
FREQ_RE = re.compile(
    r"(once daily|twice daily|three times daily|every \d+\s*hours?|"
    r"once a day|bid|tid|qid|q\d+h|weekly|once|daily|at bedtime|qhs)",
    re.IGNORECASE,
)
HEADER_RE = re.compile(
    r"^(synthetic|not a real|name|patient|dob|mrn|date|rx date|"
    r"indication|medications|labs|prescription|note|address)\b",
    re.IGNORECASE,
)
ILLEGIBLE_RE = re.compile(
    r"(\?{2,}|illegible|unreadable|cannot read|smudged|undecipherable)",
    re.IGNORECASE,
)
LAB_RE = re.compile(
    r"\b(cbc|bmp|cmp|inr|pt/inr|labs?|lab draw|phlebotomy|blood draw|"
    r"complete blood count|basic metabolic)\b",
    re.IGNORECASE,
)

ROUTE_RULES: list[tuple[re.Pattern[str], Route, ImpliedService]] = [
    (re.compile(r"\b(iv infusion|infusion|intravenous|ivp|iv push|\biv\b)", re.I), Route.IV, ImpliedService.INFUSION),
    (re.compile(r"\b(im\b|intramuscular)", re.I), Route.IM, ImpliedService.INJECTION),
    (re.compile(r"\b(subcut|subcutaneous|\bsc\b|\bsq\b)", re.I), Route.SUBCUTANEOUS, ImpliedService.INJECTION),
    (re.compile(r"\b(po\b|oral|by mouth|tablet|capsule|capsule|p\.o\.)", re.I), Route.ORAL, ImpliedService.NONE),
]


class ExtractError(Exception):
    """Extraction cannot proceed (for example vision without an API key)."""


def configured_model() -> str:
    return os.environ.get("RXTRIAGE_MODEL", DEFAULT_MODEL)


def _key_env_for_model(model: str) -> str:
    prefix = model.split("/", 1)[0].lower() if "/" in model else ""
    return {
        "xai": "XAI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "azure": "AZURE_API_KEY",
    }.get(prefix, "LITELLM_API_KEY")


def api_key_available() -> bool:
    """True only when the configured model has a matching key (or LITELLM_API_KEY)."""
    model = configured_model()
    primary = os.environ.get(_key_env_for_model(model), "").strip()
    fallback = os.environ.get("LITELLM_API_KEY", "").strip()
    return bool(primary or fallback)


def is_image_path(source: str) -> bool:
    if not isinstance(source, str) or not source:
        return False
    path = Path(source)
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def load_source(source: str) -> tuple[str, bytes | None, str]:
    """Return (display_text, image_bytes_or_none, source_kind)."""

    path = Path(source)
    if path.is_file():
        if path.suffix.lower() in IMAGE_SUFFIXES:
            return str(path), path.read_bytes(), "image"
        try:
            return path.read_text(encoding="utf-8-sig"), None, "text"
        except UnicodeDecodeError as exc:
            raise ExtractError(f"Prescription file is not valid UTF-8 text: {path}") from exc
    return source, None, "text"


def extract_prescription(
    source: str,
    *,
    known_names: list[str] | None = None,
    source_kind_hint: str | None = None,
    force_offline: bool = False,
) -> ExtractResult:
    if not isinstance(source, str):
        raise ExtractError(
            f"source must be a string path or prescription text, not {type(source).__name__}"
        )
    display, image_bytes, kind = load_source(source)
    if source_kind_hint:
        kind = source_kind_hint
    input_hash = hash_bytes(image_bytes) if image_bytes is not None else hash_text(display)

    if kind == "image" and (force_offline or not api_key_available()):
        raise ExtractError(
            "Image intake needs a vision-capable model. Set XAI_API_KEY "
            "(or another LiteLLM provider key) and RXTRIAGE_MODEL, or pass text."
        )

    if force_offline or not api_key_available():
        items = extract_text_offline(display, known_names=known_names)
        return ExtractResult(
            items=items or [_unknown_item(display, "No parseable medication lines.")],
            model_used=OFFLINE_MODEL,
            source_kind="demo" if source_kind_hint == "demo" else "text",
            degraded=True,
            refusal=False,
            raw_input=display,
            input_hash=input_hash,
        )

    return _extract_with_llm(
        display,
        image_bytes=image_bytes,
        kind=kind,
        input_hash=input_hash,
    )


def extract_text_offline(text: str, known_names: list[str] | None = None) -> list[RxItem]:
    """Deterministic parser for the synthetic samples and similar structured text."""

    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if known_names is None:
        names: list[str] = []
    else:
        if not isinstance(known_names, (list, tuple)):
            raise TypeError("known_names must be a list of strings or None")
        cleaned: list[str] = []
        for name in known_names:
            if not isinstance(name, str):
                raise TypeError(f"known_names entries must be str, not {type(name).__name__}")
            stripped = name.strip()
            if stripped:
                cleaned.append(stripped)
        names = sorted(set(cleaned), key=len, reverse=True)
    items: list[RxItem] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip("-*").strip()
        line = re.sub(r"^\d+[.)]\s*", "", line)
        if not line or HEADER_RE.match(line):
            continue
        if ILLEGIBLE_RE.search(line) and not _looks_like_med_line(line, names):
            items.append(
                RxItem(
                    medication_name="unknown",
                    route=Route.UNKNOWN,
                    implied_service=ImpliedService.NONE,
                    confidence=0.15,
                    raw_span=line,
                    notes="Illegible or unreadable source line.",
                )
            )
            continue
        lab_hit = LAB_RE.search(line)
        if lab_hit and not _looks_like_med_line(line, names):
            items.append(
                RxItem(
                    medication_name=lab_hit.group(0),
                    route=Route.UNKNOWN,
                    implied_service=ImpliedService.LAB_DRAW,
                    confidence=0.88,
                    raw_span=line,
                    notes="Lab order inferred from text.",
                )
            )
            continue
        med_name = _find_known_name(line, names)
        route, service = _infer_route_and_service(line)
        strength = _first(STRENGTH_RE.search(line))
        frequency = _first(FREQ_RE.search(line))
        if med_name or route != Route.UNKNOWN or strength:
            name = med_name or _guess_name(line)
            if med_name and route != Route.UNKNOWN:
                conf = 0.86
            elif route != Route.UNKNOWN and strength:
                conf = 0.78
            elif med_name:
                conf = 0.55
            else:
                conf = 0.4
            if ILLEGIBLE_RE.search(line):
                conf = min(conf, 0.25)
            items.append(
                RxItem(
                    medication_name=name,
                    strength=strength,
                    route=route,
                    frequency=frequency,
                    implied_service=service,
                    confidence=conf,
                    raw_span=line,
                    notes=None,
                )
            )
    if ILLEGIBLE_RE.search(text) and not items:
        items.append(_unknown_item(text, "Entire prescription marked unreadable."))
    return items


def _llm_completion(**kwargs):
    """Thin wrapper so tests can mock the LiteLLM layer with no network."""
    from litellm import completion

    return completion(**kwargs)


def _extract_with_llm(
    display: str,
    *,
    image_bytes: bytes | None,
    kind: str,
    input_hash: str,
) -> ExtractResult:
    model = configured_model()
    messages = _build_messages(display, image_bytes=image_bytes)
    try:
        response = _llm_completion(
            model=model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
            drop_params=True,
        )
    except Exception as exc:
        raise ExtractError(f"LLM extraction failed: {exc}") from exc
    choices = getattr(response, "choices", None)
    if not choices:
        return ExtractResult(
            items=[_unknown_item(display, "Malformed model response: no choices.")],
            model_used=model,
            source_kind=kind,  # type: ignore[arg-type]
            degraded=True,
            refusal=False,
            raw_input=display,
            input_hash=input_hash,
        )
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    message = getattr(choice, "message", None)
    if message is None:
        refusal_text = None
        content = ""
    else:
        refusal_text = getattr(message, "refusal", None)
        content = _coerce_message_content(getattr(message, "content", None))

    refused = bool(refusal_text) or finish_reason in {
        "content_filter",
        "content_filter_policy",
        "refusal",
    }
    if refused or not str(content).strip():
        note = refusal_text or f"Model stop reason: {finish_reason or 'empty'}"
        return ExtractResult(
            items=[_unknown_item(display, f"Model refused or returned no content ({note}).")],
            model_used=model,
            source_kind=kind,  # type: ignore[arg-type]
            degraded=True,
            refusal=True,
            raw_input=display,
            input_hash=input_hash,
        )

    items = _items_from_model_json(str(content), fallback_text=display)
    return ExtractResult(
        items=items,
        model_used=model,
        source_kind=kind,  # type: ignore[arg-type]
        degraded=False,
        refusal=False,
        raw_input=display,
        input_hash=input_hash,
    )


def _build_messages(display: str, image_bytes: bytes | None) -> list[dict[str, Any]]:
    if image_bytes is None:
        return [
            {"role": "system", "content": EXTRACT_INSTRUCTIONS},
            {"role": "user", "content": display},
        ]
    import base64

    suffix = Path(display).suffix.lower() if display else ".jpg"
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(suffix, "image/jpeg")
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return [
        {"role": "system", "content": EXTRACT_INSTRUCTIONS},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Read this prescription image, including handwriting."},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        },
    ]


def _items_from_model_json(content: str, *, fallback_text: str) -> list[RxItem]:
    payload = _parse_json_payload(content)
    raw_items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(raw_items, list) or not raw_items:
        return [_unknown_item(fallback_text, "Model JSON had no items.")]
    items: list[RxItem] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        try:
            items.append(RxItem.model_validate(raw))
        except Exception:
            name = raw.get("medication_name")
            if not isinstance(name, str) or not name.strip():
                name = "unknown"
            items.append(
                RxItem(
                    medication_name=name.strip() or "unknown",
                    confidence=0.2,
                    raw_span=str(raw)[:200],
                    notes="Item failed schema checks; routed for doctor review.",
                )
            )
    return items or [_unknown_item(fallback_text, "Model JSON had no valid items.")]


def _coerce_message_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _parse_json_payload(content: str) -> dict[str, Any]:
    if not isinstance(content, str):
        content = "" if content is None else str(content)
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {"items": data}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                return data if isinstance(data, dict) else {"items": data}
            except json.JSONDecodeError:
                return {}
        return {}


def _unknown_item(text: str, note: str) -> RxItem:
    snippet = " ".join(text.split())[:180]
    return RxItem(
        medication_name="unknown",
        route=Route.UNKNOWN,
        implied_service=ImpliedService.NONE,
        confidence=0.1,
        raw_span=snippet or None,
        notes=note,
    )


def _infer_route_and_service(line: str) -> tuple[Route, ImpliedService]:
    for pattern, route, service in ROUTE_RULES:
        if pattern.search(line):
            if route == Route.IV and re.search(r"\biv push\b", line, re.I) and "infusion" not in line.lower():
                return Route.IV, ImpliedService.INJECTION
            return route, service
    return Route.UNKNOWN, ImpliedService.NONE


def _find_known_name(line: str, names: list[str]) -> str | None:
    lower = line.lower()
    for name in names:
        if re.search(rf"\b{re.escape(name.lower())}\b", lower):
            return name
    return None


def _looks_like_med_line(line: str, names: list[str]) -> bool:
    if _find_known_name(line, names):
        return True
    if STRENGTH_RE.search(line) and _infer_route_and_service(line)[0] != Route.UNKNOWN:
        return True
    return False


def _guess_name(line: str) -> str:
    cleaned = STRENGTH_RE.sub("", line)
    cleaned = FREQ_RE.sub("", cleaned)
    cleaned = re.sub(r"\b(im|iv|sc|sq|po|oral|tablet|capsules?|injection|infusion)\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"[^A-Za-z0-9 \-]", " ", cleaned)
    token = " ".join(cleaned.split())
    return token[:80] if token else "unknown"


def _first(match: re.Match[str] | None) -> str | None:
    return match.group(0).strip() if match else None
