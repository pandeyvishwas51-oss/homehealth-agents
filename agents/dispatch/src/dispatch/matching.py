"""Deterministic provider scoring and team assembly.

No network. No model. Every number below is fixed so tests can pin it.

Score = weighted sum of:
  skill_coverage  fraction of required skills the provider has
  proximity       1 at 0 km, 0 at MAX_DISTANCE_KM and beyond
  availability    0.5 if overlap just covers duration, 1.0 if the
                  whole visit window is free
  credentials     1 if every required credential is present and not
                  expired on the visit date, else 0
  load            1 at 0 assigned visits, 0 at MAX_LOAD and above

Hard rejects (eligible=False):
  missing a required skill for the role being scored
  missing or lapsed required credential
  overlap shorter than visit duration
  any existing booking that overlaps the visit window

Priority only changes weights, never hard-reject rules.
STAT spends more weight on proximity. ROUTINE spends more on load.

Multi-skill visits: enumerate minimal covering teams (one person who
has every skill, or a small set whose skills union covers the request).
Team members must share a common free interval long enough for the
visit. Team score is the mean member score minus a coordination
penalty per extra person.
"""

from __future__ import annotations

from datetime import datetime
from itertools import combinations, product
from math import hypot, isfinite
from typing import Sequence

from dispatch.models import (
    SERVICE_SPECS,
    Candidate,
    ConflictFlag,
    Credential,
    Priority,
    Provider,
    ScoreBreakdown,
    TeamMember,
    TimeWindow,
    VisitRequest,
    requirements_for,
)

MAX_DISTANCE_KM = 15.0
MAX_LOAD = 5
CLOSE_CALL_DELTA = 0.08
TEAM_COORDINATION_PENALTY = 0.08
DEFAULT_UNKNOWN_AREA_KM = 12.0
TIGHT_WINDOW_SLACK_MINUTES = 15
MAX_PROVIDERS_PER_COVER = 32
MAX_TEAM_CARTESIAN = 20000
MAX_WINDOW_MISMATCH_FLAGS = 16

# Fictional Ridgeport demo district. Coordinates are km offsets from
# 999001 so Euclidean distance is kilometres.
AREA_COORDS: dict[str, tuple[float, float]] = {
    "999001": (0.0, 0.0),
    "999002": (0.0, 5.0),
    "999003": (0.0, -5.0),
    "999004": (5.0, 0.0),
    "999005": (-5.0, 0.0),
    "999006": (4.0, 4.0),
    "999007": (-4.0, 5.0),
    "999008": (4.0, -5.0),
}

AREA_NAMES: dict[str, str] = {
    "999001": "Ridgeport Central (synthetic)",
    "999002": "Ridgeport East (synthetic)",
    "999003": "Ridgeport West (synthetic)",
    "999004": "Ridgeport North (synthetic)",
    "999005": "Ridgeport South (synthetic)",
    "999006": "Ridgeport Northeast (synthetic)",
    "999007": "Ridgeport Southeast (synthetic)",
    "999008": "Ridgeport Northwest (synthetic)",
}


class ScoredTeam:
    """Internal ranked covering set (solo or multi-person)."""

    def __init__(
        self,
        members: list[TeamMember],
        score: float,
        common_overlap_minutes: int,
    ) -> None:
        self.members = members
        self.score = score
        self.common_overlap_minutes = common_overlap_minutes

    @property
    def member_ids(self) -> tuple[str, ...]:
        return tuple(sorted(member.provider_id for member in self.members))

    def label(self) -> str:
        return " + ".join(member.provider_name for member in self.members)


class MatchResult:
    """Output of match_request, before any LLM wording."""

    def __init__(
        self,
        request: VisitRequest,
        candidates: list[Candidate],
        teams: list[ScoredTeam],
        conflicts: list[ConflictFlag],
        close_call: bool,
        close_call_with: str | None,
    ) -> None:
        self.request = request
        self.candidates = candidates
        self.teams = teams
        self.conflicts = conflicts
        self.close_call = close_call
        self.close_call_with = close_call_with

    @property
    def recommended(self) -> ScoredTeam | None:
        return self.teams[0] if self.teams else None


def score_weights(priority: Priority) -> dict[str, float]:
    if not isinstance(priority, Priority):
        try:
            priority = Priority(priority)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unknown priority: {priority!r}") from exc
    if priority == Priority.STAT:
        return {
            "skill_coverage": 0.30,
            "proximity": 0.30,
            "availability": 0.20,
            "credentials": 0.15,
            "load": 0.05,
        }
    if priority == Priority.URGENT:
        return {
            "skill_coverage": 0.30,
            "proximity": 0.25,
            "availability": 0.20,
            "credentials": 0.15,
            "load": 0.10,
        }
    return {
        "skill_coverage": 0.30,
        "proximity": 0.20,
        "availability": 0.20,
        "credentials": 0.15,
        "load": 0.15,
    }


def distance_km(area_a: str, area_b: str) -> float:
    if area_a not in AREA_COORDS or area_b not in AREA_COORDS:
        return DEFAULT_UNKNOWN_AREA_KM
    x1, y1 = AREA_COORDS[area_a]
    x2, y2 = AREA_COORDS[area_b]
    return hypot(x1 - x2, y1 - y2)


def proximity_score(distance: float) -> float:
    if isinstance(distance, bool) or not isinstance(distance, (int, float)):
        raise ValueError("distance must be a finite number")
    distance = float(distance)
    if not isfinite(distance):
        raise ValueError("distance must be a finite number")
    if distance <= 0:
        return 1.0
    return max(0.0, 1.0 - distance / MAX_DISTANCE_KM)


def load_score(current_load: int) -> float:
    if isinstance(current_load, bool) or not isinstance(current_load, int):
        raise ValueError("current_load must be an int")
    if current_load <= 0:
        return 1.0
    return max(0.0, 1.0 - current_load / MAX_LOAD)


def windows_overlap(left: TimeWindow, right: TimeWindow) -> bool:
    return left.start < right.end and right.start < left.end


def intersect_pair(left: TimeWindow, right: TimeWindow) -> TimeWindow | None:
    start = max(left.start, right.start)
    end = min(left.end, right.end)
    if start < end:
        return TimeWindow(start=start, end=end)
    return None


def merge_intervals(windows: Sequence[TimeWindow]) -> list[TimeWindow]:
    if windows is None:
        raise ValueError("windows is required")
    if not windows:
        return []
    ordered = sorted(windows, key=lambda item: (item.start, item.end))
    merged = [ordered[0]]
    for current in ordered[1:]:
        last = merged[-1]
        if current.start <= last.end:
            merged[-1] = TimeWindow(
                start=last.start, end=max(last.end, current.end)
            )
        else:
            merged.append(current)
    return merged


def intersect_interval_lists(
    left: Sequence[TimeWindow], right: Sequence[TimeWindow]
) -> list[TimeWindow]:
    found: list[TimeWindow] = []
    for a in left:
        for b in right:
            piece = intersect_pair(a, b)
            if piece is not None:
                found.append(piece)
    return merge_intervals(found)


def longest_minutes(windows: Sequence[TimeWindow]) -> int:
    if not windows:
        return 0
    return int(max(item.minutes() for item in windows))


def total_overlap_minutes(
    availability: Sequence[TimeWindow], visit: TimeWindow
) -> int:
    clipped = intersect_interval_lists(list(availability), [visit])
    return int(sum(item.minutes() for item in clipped))


def common_overlap(
    providers: Sequence[Provider], visit: TimeWindow
) -> list[TimeWindow]:
    common: list[TimeWindow] = [visit]
    for provider in providers:
        common = intersect_interval_lists(common, provider.availability)
        if not common:
            return []
    return common


def availability_score(overlap_minutes: float, window_minutes: float, duration: int) -> float:
    try:
        overlap_minutes = float(overlap_minutes)
        window_minutes = float(window_minutes)
        duration = float(duration)
    except (TypeError, ValueError) as exc:
        raise ValueError("availability_score expects numeric arguments") from exc
    if not all(isfinite(value) for value in (overlap_minutes, window_minutes, duration)):
        raise ValueError("availability_score expects finite numbers")
    if overlap_minutes < duration:
        return 0.0
    if window_minutes <= 0:
        return 0.0
    ratio = min(1.0, overlap_minutes / window_minutes)
    return 0.5 + 0.5 * ratio


def credential_valid_on(
    credentials: Sequence[Credential], kind: str, on_date
) -> bool:
    if on_date is None:
        raise ValueError("on_date is required")
    if credentials is None:
        raise ValueError("credentials is required")
    for credential in credentials:
        if credential.kind == kind and credential.expires_on >= on_date:
            return True
    return False


def missing_credentials(
    provider: Provider, required: Sequence[str], on_date
) -> list[str]:
    missing: list[str] = []
    for kind in required:
        if not credential_valid_on(provider.credentials, kind, on_date):
            missing.append(kind)
    return missing


def lapsed_credentials(
    provider: Provider, required: Sequence[str], on_date
) -> list[str]:
    lapsed: list[str] = []
    for kind in required:
        matching = [item for item in provider.credentials if item.kind == kind]
        if matching and all(item.expires_on < on_date for item in matching):
            lapsed.append(kind)
    return lapsed


def is_double_booked(provider: Provider, visit: TimeWindow) -> BookingOverlap | None:
    for booking in provider.bookings:
        if windows_overlap(booking.window, visit):
            return BookingOverlap(visit_id=booking.visit_id, window=booking.window)
    return None


class BookingOverlap:
    def __init__(self, visit_id: str, window: TimeWindow) -> None:
        self.visit_id = visit_id
        self.window = window


def services_covered_by(provider: Provider, services: Sequence[str], on_date) -> list[str]:
    covered: list[str] = []
    skill_set = set(provider.skills)
    for service in services:
        spec = SERVICE_SPECS.get(service)
        if spec is None:
            raise ValueError(
                f"unknown services: {[service]}. known: {sorted(SERVICE_SPECS)}"
            )
        if not set(spec.skills).issubset(skill_set):
            continue
        if missing_credentials(provider, spec.credentials, on_date):
            continue
        covered.append(service)
    return covered


def score_provider(
    request: VisitRequest,
    provider: Provider,
    services: Sequence[str] | None = None,
) -> Candidate:
    """Score one provider against a service subset (default: the full request)."""
    target_services = list(services) if services is not None else list(request.services)
    required_skills, required_credentials = requirements_for(target_services)
    visit_date = request.window.start.date()
    weights = score_weights(request.priority)

    skill_have = [skill for skill in required_skills if skill in set(provider.skills)]
    skill_missing = [skill for skill in required_skills if skill not in set(provider.skills)]
    skill_value = (
        len(skill_have) / len(required_skills) if required_skills else 1.0
    )

    area = provider.active_area()
    distance = distance_km(area, request.area)
    prox_value = proximity_score(distance)

    overlap = total_overlap_minutes(provider.availability, request.window)
    avail_value = availability_score(
        overlap, request.window.minutes(), request.duration_minutes
    )

    cred_missing = missing_credentials(provider, required_credentials, visit_date)
    cred_lapsed = lapsed_credentials(provider, required_credentials, visit_date)
    cred_value = 0.0 if cred_missing else 1.0

    load_value = load_score(provider.current_load)

    total = (
        weights["skill_coverage"] * skill_value
        + weights["proximity"] * prox_value
        + weights["availability"] * avail_value
        + weights["credentials"] * cred_value
        + weights["load"] * load_value
    )
    total = round(total, 4)

    reasons: list[str] = []
    if skill_missing:
        reasons.append("missing skills: " + ", ".join(skill_missing))
    if cred_lapsed:
        reasons.append("lapsed credentials: " + ", ".join(cred_lapsed))
    elif cred_missing:
        reasons.append("missing credentials: " + ", ".join(cred_missing))
    if overlap < request.duration_minutes:
        reasons.append(
            f"availability overlap {overlap} min is shorter than "
            f"{request.duration_minutes} min visit"
        )
    booking = is_double_booked(provider, request.window)
    if booking is not None:
        reasons.append(
            f"double-booked with {booking.visit_id} "
            f"({_fmt(booking.window.start)}-{_fmt(booking.window.end)})"
        )

    eligible = not reasons
    covered_services = services_covered_by(provider, request.services, visit_date)

    return Candidate(
        provider_id=provider.id,
        provider_name=provider.name,
        score=total if eligible else round(total, 4),
        breakdown=ScoreBreakdown(
            skill_coverage=round(skill_value, 4),
            proximity=round(prox_value, 4),
            availability=round(avail_value, 4),
            credentials=round(cred_value, 4),
            load=round(load_value, 4),
            total=total,
        ),
        eligible=eligible,
        reject_reasons=reasons,
        covered_skills=skill_have,
        covered_services=covered_services,
        overlap_minutes=overlap,
        distance_km=round(distance, 2),
        current_load=provider.current_load,
    )


def _fmt(moment: datetime) -> str:
    return moment.strftime("%H:%M")


def _is_minimal_cover(
    combo: tuple[Provider, ...],
    services: list[str],
    on_date,
) -> bool:
    if not _union_covers(combo, services, on_date):
        return False
    if len(combo) == 1:
        return True
    for size in range(1, len(combo)):
        for subset in combinations(combo, size):
            if _union_covers(subset, services, on_date):
                return False
    return True


def _union_covers(
    providers: Sequence[Provider], services: Sequence[str], on_date
) -> bool:
    covered: set[str] = set()
    for provider in providers:
        covered.update(services_covered_by(provider, services, on_date))
    return set(services).issubset(covered)


def _assign_services(
    members: Sequence[Provider],
    request: VisitRequest,
    scores_by_id: dict[str, dict[str, Candidate]],
) -> dict[str, list[str]]:
    """Greedy: each service goes to the covering member with the highest role score."""
    assigned: dict[str, list[str]] = {provider.id: [] for provider in members}
    visit_date = request.window.start.date()
    for service in request.services:
        options: list[tuple[float, str]] = []
        for provider in members:
            if service in services_covered_by(provider, [service], visit_date):
                role_score = scores_by_id[provider.id][service].score
                options.append((role_score, provider.id))
        if not options:
            continue
        options.sort(key=lambda item: (-item[0], item[1]))
        assigned[options[0][1]].append(service)
    return assigned


def _best_role_score(
    provider: Provider,
    request: VisitRequest,
    role_scores: dict[str, dict[str, Candidate]],
) -> float:
    return max(
        (
            role_scores[provider.id][service].score
            for service in request.services
            if role_scores[provider.id][service].eligible
        ),
        default=0.0,
    )


def _trim_groups(
    groups: list[list[Provider]], limit: int
) -> tuple[list[list[Provider]], bool]:
    prod = 1
    for group in groups:
        prod *= max(len(group), 1)
        if prod > limit:
            break
    if prod <= limit:
        return groups, False
    cap = max(1, int(limit ** (1.0 / max(len(groups), 1))))
    return [group[:cap] for group in groups], True


def _try_team(
    combo: Sequence[Provider],
    request: VisitRequest,
    role_scores: dict[str, dict[str, Candidate]],
) -> tuple[ScoredTeam | None, ConflictFlag | None]:
    shared = common_overlap(combo, request.window)
    overlap_min = longest_minutes(shared)
    if overlap_min < request.duration_minutes:
        flag = ConflictFlag(
            code="window_mismatch",
            message=(
                "covering set "
                + " + ".join(person.name for person in combo)
                + f" has only {overlap_min} min in common"
            ),
        )
        return None, flag
    assigned = _assign_services(combo, request, role_scores)
    members: list[TeamMember] = []
    member_scores: list[float] = []
    for provider in combo:
        services = assigned[provider.id]
        if not services:
            continue
        role = score_provider(request, provider, services)
        skills, _ = requirements_for(services)
        members.append(
            TeamMember(
                provider_id=provider.id,
                provider_name=provider.name,
                role_skills=list(skills),
                assigned_services=services,
                score=role.score,
                overlap_minutes=role.overlap_minutes,
                distance_km=role.distance_km,
                current_load=provider.current_load,
            )
        )
        member_scores.append(role.score)
    if len(members) != len(combo):
        return None, None
    mean = sum(member_scores) / len(member_scores)
    penalty = TEAM_COORDINATION_PENALTY * (len(members) - 1)
    team_score = round(mean - penalty, 4)
    members.sort(key=lambda item: item.provider_id)
    return (
        ScoredTeam(
            members=members,
            score=team_score,
            common_overlap_minutes=overlap_min,
        ),
        None,
    )


def assemble_teams(
    request: VisitRequest,
    providers: Sequence[Provider],
    role_scores: dict[str, dict[str, Candidate]],
) -> tuple[list[ScoredTeam], list[ConflictFlag]]:
    """Build minimal covering teams from providers eligible for at least one service."""
    visit_date = request.window.start.date()
    team_pool: list[Provider] = []
    seen: set[str] = set()
    for service in request.services:
        for provider in providers:
            if role_scores[provider.id][service].eligible and provider.id not in seen:
                team_pool.append(provider)
                seen.add(provider.id)

    flags: list[ConflictFlag] = []
    if not team_pool:
        return [], flags

    by_cover: dict[tuple[str, ...], list[Provider]] = {}
    for provider in team_pool:
        covered = tuple(
            services_covered_by(provider, request.services, visit_date)
        )
        if not covered:
            continue
        by_cover.setdefault(covered, []).append(provider)

    target = frozenset(request.services)
    truncated = False
    for covered, group in list(by_cover.items()):
        group.sort(
            key=lambda person: (
                -_best_role_score(person, request, role_scores),
                person.id,
            )
        )
        # Keep every solo candidate. Cap only partial-cover groups used in teams.
        if not target.issubset(covered) and len(group) > MAX_PROVIDERS_PER_COVER:
            by_cover[covered] = group[:MAX_PROVIDERS_PER_COVER]
            truncated = True
        else:
            by_cover[covered] = group

    covers = list(by_cover.keys())
    teams: list[ScoredTeam] = []
    mismatch_flags = 0
    max_size = min(len(request.services), len(covers))

    for size in range(1, max_size + 1):
        for combo_covers in combinations(covers, size):
            union: set[str] = set()
            for cover in combo_covers:
                union.update(cover)
            if not target.issubset(union):
                continue
            if size > 1:
                redundant = False
                for sub_size in range(1, size):
                    for sub in combinations(combo_covers, sub_size):
                        sub_union: set[str] = set()
                        for cover in sub:
                            sub_union.update(cover)
                        if target.issubset(sub_union):
                            redundant = True
                            break
                    if redundant:
                        break
                if redundant:
                    continue
            groups = [by_cover[cover] for cover in combo_covers]
            if size > 1:
                groups, trimmed = _trim_groups(groups, MAX_TEAM_CARTESIAN)
                if trimmed:
                    truncated = True
            for people in product(*groups):
                ids = [person.id for person in people]
                if len(ids) != len(set(ids)):
                    continue
                if not _is_minimal_cover(people, list(request.services), visit_date):
                    continue
                team, flag = _try_team(people, request, role_scores)
                if flag is not None:
                    if mismatch_flags < MAX_WINDOW_MISMATCH_FLAGS:
                        flags.append(flag)
                        mismatch_flags += 1
                    continue
                if team is not None:
                    teams.append(team)

    if truncated:
        flags.append(
            ConflictFlag(
                code="roster_truncated",
                message=(
                    "team search used at most "
                    f"{MAX_PROVIDERS_PER_COVER} providers per skill pattern"
                ),
            )
        )

    teams.sort(key=lambda team: (-team.score, len(team.members), team.member_ids))
    return teams, flags


def _candidate_sort_key(candidate: Candidate) -> tuple[int, float, str]:
    return (0 if candidate.eligible else 1, -candidate.score, candidate.provider_id)


def match_request(
    request: VisitRequest, providers: Sequence[Provider]
) -> MatchResult:
    if request is None:
        raise TypeError("request is required")
    if not isinstance(request, VisitRequest):
        raise TypeError("request must be a VisitRequest")
    if providers is None:
        raise TypeError("providers is required")
    if isinstance(providers, (str, bytes)):
        raise TypeError("providers must be a sequence of Provider")
    try:
        providers = list(providers)
    except TypeError as exc:
        raise TypeError("providers must be a sequence of Provider") from exc
    for provider in providers:
        if not isinstance(provider, Provider):
            raise TypeError("providers must be a sequence of Provider")
    if not providers:
        return MatchResult(
            request=request,
            candidates=[],
            teams=[],
            conflicts=[
                ConflictFlag(
                    code="no_eligible_provider",
                    message="provider list is empty",
                )
            ],
            close_call=False,
            close_call_with=None,
        )

    ids = [provider.id for provider in providers]
    if len(ids) != len(set(ids)):
        raise ValueError("provider ids must be unique")

    full_scores = {
        provider.id: score_provider(request, provider) for provider in providers
    }
    role_scores: dict[str, dict[str, Candidate]] = {}
    for provider in providers:
        role_scores[provider.id] = {
            service: score_provider(request, provider, [service])
            for service in request.services
        }

    candidates = sorted(full_scores.values(), key=_candidate_sort_key)

    teams, team_flags = assemble_teams(request, providers, role_scores)

    conflicts: list[ConflictFlag] = list(team_flags)
    visit_date = request.window.start.date()

    if request.area not in AREA_COORDS:
        conflicts.append(
            ConflictFlag(
                code="unknown_area",
                message=(
                    f"area {request.area} is not in the Ridgeport map; "
                    f"distance defaults to {DEFAULT_UNKNOWN_AREA_KM:.0f} km"
                ),
            )
        )

    for provider in providers:
        full = full_scores[provider.id]
        _, required_credentials = requirements_for(list(request.services))
        lapsed = lapsed_credentials(provider, required_credentials, visit_date)
        if lapsed:
            conflicts.append(
                ConflictFlag(
                    code="lapsed_credential",
                    message=(
                        f"{provider.name} has lapsed {', '.join(lapsed)} "
                        f"on {visit_date.isoformat()}"
                    ),
                    provider_id=provider.id,
                )
            )
        booking = is_double_booked(provider, request.window)
        skill_set = set(provider.skills)
        required_skills, _ = requirements_for(list(request.services))
        has_any_skill = bool(skill_set.intersection(required_skills))
        if booking is not None and has_any_skill:
            conflicts.append(
                ConflictFlag(
                    code="double_booked",
                    message=(
                        f"{provider.name} overlaps {booking.visit_id} "
                        f"{_fmt(booking.window.start)}-{_fmt(booking.window.end)}"
                    ),
                    provider_id=provider.id,
                )
            )
        if (
            not full.eligible
            and "missing skills" not in " ".join(full.reject_reasons)
            and any("availability overlap" in reason for reason in full.reject_reasons)
            and has_any_skill
        ):
            conflicts.append(
                ConflictFlag(
                    code="no_availability",
                    message=(
                        f"{provider.name} has no window long enough for this visit"
                    ),
                    provider_id=provider.id,
                )
            )

    if not teams:
        conflicts.append(
            ConflictFlag(
                code="no_eligible_provider",
                message="no provider or team covers the skills, credentials, and window",
            )
        )
    else:
        top = teams[0]
        if any(member.current_load >= 4 for member in top.members):
            busy = [
                member.provider_name
                for member in top.members
                if member.current_load >= 4
            ]
            conflicts.append(
                ConflictFlag(
                    code="high_load",
                    message="recommended load is already high: " + ", ".join(busy),
                    provider_id=top.members[0].provider_id,
                )
            )
        if top.common_overlap_minutes < request.duration_minutes + TIGHT_WINDOW_SLACK_MINUTES:
            conflicts.append(
                ConflictFlag(
                    code="tight_window",
                    message=(
                        f"shared free time is {top.common_overlap_minutes} min "
                        f"for a {request.duration_minutes} min visit"
                    ),
                )
            )

    close_call = False
    close_call_with = None
    if len(teams) >= 2:
        gap = teams[0].score - teams[1].score
        if gap <= CLOSE_CALL_DELTA:
            close_call = True
            close_call_with = teams[1].label()
            conflicts.append(
                ConflictFlag(
                    code="close_call",
                    message=(
                        f"{teams[0].label()} leads {teams[1].label()} "
                        f"by {gap:.4f}"
                    ),
                )
            )

    return MatchResult(
        request=request,
        candidates=candidates,
        teams=teams,
        conflicts=dedupe_flags(conflicts),
        close_call=close_call,
        close_call_with=close_call_with,
    )


def dedupe_flags(flags: list[ConflictFlag]) -> list[ConflictFlag]:
    unique: list[ConflictFlag] = []
    seen: set[tuple[str, str | None, str]] = set()
    for flag in flags:
        key = (flag.code, flag.provider_id, flag.message)
        if key in seen:
            continue
        seen.add(key)
        unique.append(flag)
    return unique
