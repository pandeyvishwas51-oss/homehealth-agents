from datetime import date, timedelta

from grow.models import Patient

AS_OF = date(2026, 8, 22)


def make_patient(
    patient_id: str,
    *,
    days: int,
    visits: int,
    services: list[str] | None = None,
    area: str = "Westfield",
    satisfaction: float | None = None,
    opted_in: bool = True,
    as_of: date = AS_OF,
) -> Patient:
    return Patient(
        id=patient_id,
        last_visit=as_of - timedelta(days=days),
        visit_count=visits,
        service_types=services if services is not None else ["nursing"],
        area=area,
        satisfaction=satisfaction,
        opted_in=opted_in,
    )
