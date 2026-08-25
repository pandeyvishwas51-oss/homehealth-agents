from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from rxtriage.models import ImpliedService, RiskClass, Route, RxItem, ServiceMatch

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = REPO_ROOT / "samples"


_UNSET = object()


def llm_response(
    content: object = "",
    *,
    finish_reason: str | None = "stop",
    refusal: str | None = None,
    choices: list | None = None,
    message: object = _UNSET,
) -> SimpleNamespace:
    """Build a LiteLLM-shaped completion object for tests. No network."""
    if choices is not None:
        return SimpleNamespace(choices=choices)
    if message is _UNSET:
        message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=message)]
    )


def make_item(
    name: str = "ceftriaxone",
    *,
    strength: str | None = "1 g",
    route: Route = Route.IM,
    frequency: str | None = "once daily",
    service: ImpliedService = ImpliedService.INJECTION,
    confidence: float = 0.9,
) -> RxItem:
    return RxItem(
        medication_name=name,
        strength=strength,
        route=route,
        frequency=frequency,
        implied_service=service,
        confidence=confidence,
    )


def make_match(
    *,
    catalog_matched: bool = True,
    home_deliverable: bool = True,
    requires_doctor_signoff: bool = False,
    risk_class: RiskClass = RiskClass.LOW,
    medication_known: bool = True,
    medication_controlled: bool = False,
    medication_high_risk: bool = False,
    constraints: list[str] | None = None,
    service_id: str | None = "im_injection",
    service_name: str | None = "IM injection",
) -> ServiceMatch:
    return ServiceMatch(
        service_id=service_id,
        service_name=service_name,
        catalog_matched=catalog_matched,
        home_deliverable=home_deliverable,
        requires_nurse=True,
        requires_doctor_signoff=requires_doctor_signoff,
        risk_class=risk_class,
        constraints=constraints or [],
        medication_known=medication_known,
        medication_controlled=medication_controlled,
        medication_high_risk=medication_high_risk,
        matched_medication="ceftriaxone" if medication_known else None,
    )
