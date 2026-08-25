"""Append-only JSONL audit log for every workforce recommendation."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from workforce.models import WorkforceIntake, WorkforcePlan

DEFAULT_AUDIT_NAME = ".workforce_audit.jsonl"


def default_audit_path() -> Path:
    override = os.environ.get("WORKFORCE_AUDIT_LOG")
    if override:
        return Path(override)
    return Path.cwd() / DEFAULT_AUDIT_NAME


def record_recommendation(
    *,
    intake: WorkforceIntake,
    plan: WorkforcePlan,
    path: Path | None = None,
) -> Path:
    target = path or default_audit_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "as_of": intake.as_of.isoformat(),
        "inputs": {
            "provider_ids": [provider.id for provider in intake.providers],
            "provider_count": len(intake.providers),
            "forecast_blocks": len(intake.forecast.blocks),
            "proposed_shifts": len(intake.proposed_shifts),
            "config": {
                "expiry_warning_days": intake.expiry_warning_days,
                "weekly_hours_cap": intake.weekly_hours_cap,
                "consecutive_days_cap": intake.consecutive_days_cap,
                "min_rest_hours": intake.min_rest_hours,
                "low_utilization": intake.low_utilization,
                "hours_per_visit": intake.hours_per_visit,
                "lookback_days": intake.lookback_days,
            },
        },
        "recommendation": {
            "coverage": [gap.model_dump(mode="json") for gap in plan.coverage],
            "compliance": [flag.model_dump(mode="json") for flag in plan.compliance],
            "wellbeing": [flag.model_dump(mode="json") for flag in plan.wellbeing],
            "suggested_actions": [
                action.model_dump(mode="json") for action in plan.suggested_actions
            ],
            "draft_messages": [
                message.model_dump(mode="json") for message in plan.draft_messages
            ],
        },
        "reason": plan.summary,
        "explanation_source": plan.explanation_source,
        "model": plan.model,
        "needs_ops_confirmation": plan.needs_ops_confirmation,
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")
    return target
