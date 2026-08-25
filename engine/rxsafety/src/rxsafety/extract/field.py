"""Config-driven FieldExtractor: locate a value in a raw source and check its contract."""

from __future__ import annotations

from typing import Any, Iterable

from rxsafety.models import (
    ContractResult,
    ContractSpec,
    FieldExtractorConfig,
    LocateResult,
)


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        parts = [as_text(item) for item in value]
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        parts = [as_text(v) for v in value.values()]
        return "\n".join(p for p in parts if p)
    return str(value).strip()


def is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict, tuple, set)):
        if not value:
            return True
        return all(is_empty(v) for v in (value.values() if isinstance(value, dict) else value))
    return False


def split_path(path: str) -> list[str]:
    return [part for part in path.replace("[", ".").replace("]", "").split(".") if part]


def walk_path(obj: Any, path: str) -> Any:
    if not path:
        return obj
    current = obj
    for part in split_path(path):
        if current is None:
            return None
        if isinstance(current, list):
            if part.isdigit():
                idx = int(part)
                if 0 <= idx < len(current):
                    current = current[idx]
                    continue
            return None
        if isinstance(current, dict):
            if part in current:
                current = current[part]
                continue
            return None
        return None
    return current


def resolve_document(raw: Any, document_root: str) -> Any:
    """Unwrap {results: [doc, ...]} when document_root says so."""
    payload = raw
    if hasattr(raw, "payload"):
        payload = raw.payload
    if not isinstance(payload, dict):
        return payload
    root = (document_root or "").strip()
    if not root or root in {"", ".", "payload"}:
        return payload
    walked = walk_path(payload, root)
    if walked is not None:
        return walked
    if root.startswith("results") and isinstance(payload.get("results"), list):
        return payload
    return payload


class FieldExtractor:
    """A versioned, config-driven locator plus a contract (type / required / enum)."""

    def __init__(self, config: FieldExtractorConfig) -> None:
        if not isinstance(config, FieldExtractorConfig):
            raise TypeError("FieldExtractor expects a FieldExtractorConfig")
        self.config = config

    @property
    def field_name(self) -> str:
        return self.config.field_name

    @property
    def version(self) -> int:
        return self.config.version

    def locators(self) -> list[str]:
        ordered: list[str] = []
        for key in [self.config.locator, *self.config.aliases]:
            if key and key not in ordered:
                ordered.append(key)
        return ordered

    def locate(self, raw: Any) -> LocateResult:
        document = resolve_document(raw, self.config.document_root)
        last_empty: LocateResult | None = None
        for path in self.locators():
            value = self._read(document, path)
            text = as_text(value)
            empty = is_empty(value)
            result = LocateResult(
                value=value,
                path_used=path,
                confidence=1.0 if not empty else 0.0,
                empty=empty,
                text=text,
            )
            if not empty:
                return result
            last_empty = result
        if last_empty is not None:
            return last_empty
        return LocateResult(value=None, path_used=None, confidence=0.0, empty=True, text="")

    def _read(self, document: Any, path: str) -> Any:
        kind = (self.config.locator_kind or "json_key").lower()
        if kind == "json_key":
            if isinstance(document, dict) and path in document:
                return document.get(path)
            # Fall back to a dotted path if the simple key is missing.
            return walk_path(document, path)
        if kind == "json_path":
            return walk_path(document, path)
        raise ValueError(f"Unknown locator_kind: {self.config.locator_kind}")

    def check_contract(self, located: LocateResult, *, required_override: bool | None = None) -> ContractResult:
        spec = self.config.contract
        required = spec.required if required_override is None else required_override
        if located.empty:
            if required:
                return ContractResult(ok=False, reason="empty where a value is required", empty=True)
            return ContractResult(ok=True, reason="empty optional field", empty=True)
        text = located.text
        if spec.min_chars and len(text) < spec.min_chars:
            return ContractResult(
                ok=False,
                reason=f"value shorter than min_chars={spec.min_chars}",
                empty=False,
            )
        value_type = spec.value_type
        value = located.value
        if value_type == "text":
            if not isinstance(value, str) and not text:
                return ContractResult(ok=False, reason="expected text", empty=False)
        elif value_type == "text_list":
            if not isinstance(value, (list, str)) and not text:
                return ContractResult(ok=False, reason="expected text or list of text", empty=False)
        elif value_type == "enum":
            tokens = _flatten_tokens(value)
            if spec.allowed_values:
                if not any(token in spec.allowed_values for token in tokens):
                    return ContractResult(
                        ok=False,
                        reason=f"value {tokens!r} not in {spec.allowed_values}",
                        empty=False,
                    )
        if spec.allowed_values and value_type != "enum":
            tokens = _flatten_tokens(value)
            if tokens and not any(token in spec.allowed_values for token in tokens):
                return ContractResult(
                    ok=False,
                    reason=f"value {tokens!r} not in {spec.allowed_values}",
                    empty=False,
                )
        return ContractResult(ok=True, reason="ok", empty=False)

    def with_config(self, config: FieldExtractorConfig) -> FieldExtractor:
        return FieldExtractor(config)


def _flatten_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_flatten_tokens(item))
        return out
    return [str(value)]


def iter_extractors(extractors: Iterable[FieldExtractor]) -> list[FieldExtractor]:
    return list(extractors)
