from datetime import date

import pytest

from grow.models import Patient
from grow.segmenting import SegmentConfig
from helpers import AS_OF, make_patient


@pytest.fixture
def as_of() -> date:
    return AS_OF


@pytest.fixture
def config(as_of: date) -> SegmentConfig:
    return SegmentConfig(as_of=as_of)


@pytest.fixture
def roster(as_of: date) -> list[Patient]:
    """A small set covering every segment, plus one opted-out record."""
    return [
        make_patient("P-ACT-HI", days=10, visits=8, satisfaction=4.6, as_of=as_of),
        make_patient(
            "P-ACT-LO",
            days=7,
            visits=5,
            services=["physiotherapy"],
            satisfaction=3.2,
            as_of=as_of,
        ),
        make_patient(
            "P-ACT-NO",
            days=4,
            visits=6,
            services=["elder_care"],
            satisfaction=4.8,
            opted_in=False,
            as_of=as_of,
        ),
        make_patient(
            "P-LAP-HI",
            days=48,
            visits=11,
            services=["physiotherapy", "nursing"],
            satisfaction=4.1,
            as_of=as_of,
        ),
        make_patient(
            "P-LAP-LO",
            days=63,
            visits=4,
            services=["general"],
            as_of=as_of,
        ),
        make_patient(
            "P-CHU-HI",
            days=174,
            visits=14,
            services=["infusion", "nursing"],
            satisfaction=4.0,
            as_of=as_of,
        ),
        make_patient(
            "P-NEW-1",
            days=3,
            visits=1,
            services=["physiotherapy"],
            as_of=as_of,
        ),
        make_patient(
            "P-NEW-SAT",
            days=21,
            visits=2,
            services=["maternal_care"],
            satisfaction=5.0,
            as_of=as_of,
        ),
    ]
