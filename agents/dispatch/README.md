# dispatch

Decision-support matching for a home healthcare ops team. You hand it a visit
request and a roster. It ranks who to send, builds a team when a visit needs
more than one skill, and flags conflicts.

This is a demo prototype. It is not a production scheduler. It
never books a visit. An ops coordinator confirms every assignment.

All names, pincodes, licenses, and visits in `samples/` are invented. There
are no real patient or staff records.

## Two-minute demo

```bash
cd agents/dispatch
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
dispatch demo
dispatch plan samples/visit_multi.json --providers samples/providers.json --no-llm
```

`dispatch demo` uses the synthetic roster and three visits. It does not need
an API key. Each run appends a line to `.dispatch_audit.jsonl`.

## Safety

- Recommend and explain only. `needs_ops_confirmation` is always true.
- Matching is local and deterministic. No key, no network.
- Every plan writes an audit record: inputs, chosen provider or team, reason,
  timestamp, and model name (or `rules` when no model ran).
- Sample data is fake. Do not load a live roster into this prototype.

## How scoring works

`matching.py` scores each provider against the request. Weights sum to 1.0
and shift slightly with priority.

| Component        | What it measures                                         | STAT | urgent | routine |
| ---------------- | -------------------------------------------------------- | ---- | ------ | ------- |
| skill coverage   | fraction of required skills the person has               | 0.30 | 0.30   | 0.30    |
| proximity        | 1.0 at 0 km, 0.0 at 15 km                                | 0.30 | 0.25   | 0.20    |
| availability     | 0.5 if overlap just covers duration, 1.0 if the full window is free | 0.20 | 0.20 | 0.20 |
| credentials      | 1.0 if every required credential is valid on the visit date | 0.15 | 0.15 | 0.15 |
| current load     | 1.0 at 0 assigned visits, 0.0 at 5 or more               | 0.05 | 0.10   | 0.15    |

Hard rejects, regardless of score:

- missing a required skill for the role
- missing or lapsed required credential
- free overlap shorter than visit duration
- any existing booking that overlaps the visit window (end-to-end touching is allowed)

Areas are a fake Ridgeport map (`999001` to `999008`). Distance is Euclidean
on that map, in kilometres. An unknown pincode is treated as 12 km and flagged.

A visit that needs more than one skill (nurse plus x-ray tech) is a team
search. The matcher enumerates minimal covering sets, checks that the
members share a free interval long enough for the visit, and applies a 0.08
coordination penalty per extra person. A crosstrained solo can still win if
they are close and not overloaded.

Scores within 0.08 of the top pick are a close call. The plan names both.

## How this maps to a dispatch desk

1. Intake: patient area, services (injection, x-ray, infusion, wound care,
   blood draw, vitals), time window, priority, special instructions.
2. Match: skill, area, window, credentials, load, double-booking.
3. Reason: a short note for the coordinator, plus flags (lapsed license,
   overlap clash, tight window, high load).
4. Confirm: a human accepts or overrides in the real scheduling system.
   This tool does not write that booking.

Swap the JSON roster for an export from the staffing system when you
connect this to a live desk. Keep the confirm step.

## Any-LLM explanations

Matching never calls a model. The wording layer uses [LiteLLM](https://docs.litellm.ai/)
when a key is present.

Default is SpaceXAI / xAI Grok:

```bash
export XAI_API_KEY=...          # from https://console.x.ai
# optional
export DISPATCH_MODEL=xai/grok-4.6
dispatch plan samples/visit_injection.json --providers samples/providers.json
```

Other keys work through LiteLLM:

- `OPENAI_API_KEY` (default model `gpt-4o-mini`)
- `ANTHROPIC_API_KEY` (default model `anthropic/claude-3-5-sonnet-latest`)

If no key is set, the call fails, or the model returns a refusal /
`content_filter` stop reason, the note falls back to the rule-based
paragraph. `--no-llm` forces that path.

## CLI

```
dispatch plan REQUEST.json [--providers PROVIDERS.json] [--json] [--no-llm] [--model MODEL] [--audit PATH]
dispatch demo [--json] [--audit PATH]
```

## Layout

```
src/dispatch/
  models.py      VisitRequest, Provider, Candidate, DispatchPlan
  matching.py    scoring and team assembly (no I/O)
  agent.py       LiteLLM note, guarded degrade
  audit.py       append-only JSONL
  cli.py         dispatch plan / dispatch demo
samples/         synthetic roster and three visits
tests/           matching coverage, mocked LiteLLM, no network
```
