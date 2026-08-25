"""File-backed versioned store for cards, extractor configs, and heal records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rxsafety.extract.configs import default_configs
from rxsafety.extract.field import FieldExtractor
from rxsafety.models import DrugSafetyCard, FieldExtractorConfig, RepairRecord, to_jsonable
from rxsafety.paths import data_dir


class KnowledgeStore:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = data_dir(root)
        self.cards_dir = self.root / "cards"
        self.extractors_dir = self.root / "extractors"
        self.heals_dir = self.root / "heals"
        for path in (self.cards_dir, self.extractors_dir, self.heals_dir):
            path.mkdir(parents=True, exist_ok=True)
        self._extractors: dict[str, FieldExtractor] = {}
        self._extractors = self._load_or_seed_extractors()

    def extractors(self) -> dict[str, FieldExtractor]:
        return dict(self._extractors)

    def put_extractor(self, config: FieldExtractorConfig) -> FieldExtractor:
        ext = FieldExtractor(config)
        self._extractors[config.field_name] = ext
        field_dir = self.extractors_dir / config.source / config.field_name
        field_dir.mkdir(parents=True, exist_ok=True)
        version_path = field_dir / f"v{config.version}.json"
        current_path = field_dir / "current.json"
        payload = json.dumps(config.to_dict(), indent=2, sort_keys=True)
        version_path.write_text(payload + "\n", encoding="utf-8")
        current_path.write_text(payload + "\n", encoding="utf-8")
        return ext

    def apply_repair(self, record: RepairRecord) -> dict[str, FieldExtractor]:
        self.record_heal(record)
        if record.status.value == "healed" and record.new_config:
            self.put_extractor(FieldExtractorConfig.from_dict(record.new_config))
        return self.extractors()

    def put_card(self, card: DrugSafetyCard) -> Path:
        slug = _slug(card.name)
        card_dir = self.cards_dir / slug
        card_dir.mkdir(parents=True, exist_ok=True)
        path = card_dir / f"{card.knowledge_version}.json"
        current = card_dir / "current.json"
        payload = json.dumps(card.to_dict(), indent=2, ensure_ascii=True)
        path.write_text(payload + "\n", encoding="utf-8")
        current.write_text(payload + "\n", encoding="utf-8")
        return path

    def get_card(self, name: str) -> dict[str, Any] | None:
        current = self.cards_dir / _slug(name) / "current.json"
        if not current.is_file():
            return None
        data = json.loads(current.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None

    def record_heal(self, record: RepairRecord) -> Path:
        path = self.heals_dir / "repairs.jsonl"
        line = json.dumps(to_jsonable(record), sort_keys=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return path

    def recent_heals(self, limit: int = 20) -> list[dict[str, Any]]:
        path = self.heals_dir / "repairs.jsonl"
        if not path.is_file():
            return []
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                out.append(parsed)
        return out

    def extractor_versions(self) -> dict[str, int]:
        return {name: ext.version for name, ext in self._extractors.items()}

    def _load_or_seed_extractors(self) -> dict[str, FieldExtractor]:
        loaded: dict[str, FieldExtractor] = {}
        if self.extractors_dir.is_dir():
            for current in self.extractors_dir.glob("*/*/current.json"):
                try:
                    data = json.loads(current.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue
                cfg = FieldExtractorConfig.from_dict(data)
                loaded[cfg.field_name] = FieldExtractor(cfg)
        if loaded:
            return loaded
        seeded: dict[str, FieldExtractor] = {}
        for cfg in default_configs():
            seeded[cfg.field_name] = self.put_extractor(cfg)
        return seeded


def _slug(name: str) -> str:
    return name.strip().lower().replace(" ", "_")
