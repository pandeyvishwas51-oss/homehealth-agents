"""Append-only JSONL audit log for every dispatch recommendation."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dispatch.models import DispatchPlan, Provider, VisitRequest

DEFAULT_AUDIT_NAME = ".dispatch_audit.jsonl"


def default_audit_path() -> Path:
    override = os.environ.get("DISPATCH_AUDIT_LOG")
    if override:
        return Path(override)
    return Path.cwd() / DEFAULT_AUDIT_NAME


def record_recommendation(
    *,
    request: VisitRequest,
    providers: list[Provider],
    plan: DispatchPlan,
    path: Path | None = None,
) -> Path:
    target = path or default_audit_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request.id,
        "inputs": {
            "request": request.model_dump(mode="json"),
            "provider_ids": [provider.id for provider in providers],
            "provider_count": len(providers),
        },
        "chosen": [
            {
                "provider_id": member.provider_id,
                "provider_name": member.provider_name,
                "assigned_services": member.assigned_services,
                "score": member.score,
            }
            for member in plan.recommended
        ],
        "recommended_score": plan.recommended_score,
        "reason": plan.explanation,
        "explanation_source": plan.explanation_source,
        "model": plan.model,
        "conflicts": [flag.model_dump() for flag in plan.conflicts],
        "close_call": plan.close_call,
        "needs_ops_confirmation": plan.needs_ops_confirmation,
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")
    return target
