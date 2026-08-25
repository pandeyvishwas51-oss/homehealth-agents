# workforce

Decision-support staffing for a home healthcare ops team. You hand it a
provider roster and a visit forecast. It reports coverage gaps, credential
problems, and burnout or retention risk, then drafts a short note and a
provider message for a coordinator to review.

This is a demo prototype. It is not a production scheduler. It
never commits a roster and never contacts a provider. An ops coordinator
confirms every shift and every message.

All names, pincodes, licenses, hours, and forecast visits in `samples/` are
invented. There are no real patient or staff records.

## Two-minute demo

```bash
cd agents/workforce
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
workforce demo
workforce plan samples/input.json --no-llm
```

`workforce demo` uses the synthetic roster and forecast. It does not need
an API key. Each run appends a line to `.workforce_audit.jsonl`.

## Safety

- Recommend and explain only. `needs_ops_confirmation` is always true.
- Coverage, compliance, and wellbeing math is local and deterministic. No
  key, no network.
- Every plan writes an audit record: inputs, recommendation, reason,
  timestamp, and model name (or `rules` when no model ran).
- Sample data is fake. Do not load a live roster into this prototype.

## How the rules work

`planning.py` compares forecast demand to available provider-hours, then
runs credential and wellbeing checks. Thresholds live on the intake JSON.

**Coverage.** Each time block is four hours (morning 08:00-12:00, afternoon
12:00-16:00, evening 16:00-20:00). Demand hours are `expected_visits *
hours_per_visit` (default 1.0). A provider contributes up to four hours to
a cell when their home area matches, they have the required skill if one is
set, they have no expired credential on that date, and they still have
contracted hours left in that ISO week. Positive `gap_hours` is a shortage.
Negative `gap_hours` is slack. These hours are potential supply, not an
assigned roster.

**Compliance.** A credential is `expired` when `expires_on` is before
`as_of`. It is `expiring_soon` when it expires within `expiry_warning_days`
(default 30). `scheduled_beyond_expiry` is true when any recent or proposed
shift is dated after the expiry date. Expired staff are excluded from
available hours.

**Wellbeing.**

| Flag                         | Default trigger                                      |
| ---------------------------- | ---------------------------------------------------- |
| consecutive days             | 6 or more days in a row with any hours               |
| hours over cap               | more than 48 hours in the `as_of` ISO week           |
| insufficient overnight rest  | fewer than 11 hours from one day's end to the next start |
| low utilization (retention)  | lookback hours below 40% of contracted hours         |

Consecutive days at the cap plus one, hours 8 above the cap, rest 3 hours
under the minimum, or utilization under half the floor, are `high`. The
rest are `warning`.

Suggested actions follow the flags: fill a gap, cut hours, start a
credential renewal, or offer hours to underused staff. Every action still
needs ops confirmation.

## How this maps to a home healthcare workforce desk

1. Intake: skills, credentials with expiry, contracted hours, recent
   worked hours, home area, and expected visits per area per time block.
2. Plan: where Monday is short, who cannot legally work, who is already
   over hours, who has had almost no work.
3. Explain: a short note for the coordinator, plus a draft shift offer or
   a draft credential-renewal reminder.
4. Confirm: a human accepts, edits, or drops each item in the real
   scheduling and messaging system. This tool does not write that roster
   and does not send that message.

Swap the JSON roster for an export from the staffing system when you
connect this to a live desk. Keep the confirm step.

## Any-LLM wording

Planning never calls a model. The wording layer uses [LiteLLM](https://docs.litellm.ai/)
when a key is present.

Default is SpaceXAI / xAI Grok:

```bash
export XAI_API_KEY=...          # from https://console.x.ai
# optional
export WORKFORCE_MODEL=xai/grok-4.6
workforce plan samples/input.json
```

Other keys work through LiteLLM:

- `OPENAI_API_KEY` (default model `gpt-4o-mini`)
- `ANTHROPIC_API_KEY` (default model `anthropic/claude-3-5-sonnet-latest`)

If no key is set, the call fails, or the model returns a refusal /
`content_filter` stop reason, the note and drafts fall back to templates.
`--no-llm` forces that path.

## CLI

```
workforce plan INPUT.json [--json] [--no-llm] [--model MODEL] [--audit PATH]
workforce demo [--json] [--audit PATH]
```

`INPUT.json` is a `WorkforceIntake` object: `as_of`, `providers`,
`forecast`, optional `proposed_shifts`, and optional thresholds.

## Layout

```
src/workforce/
  models.py      Provider, DemandForecast, flags, WorkforcePlan
  planning.py    coverage, compliance, wellbeing (no I/O)
  agent.py       LiteLLM note and drafts, guarded degrade
  audit.py       append-only JSONL
  cli.py         workforce plan / workforce demo
samples/         synthetic roster, forecast, and combined intake
tests/           planning coverage, mocked LiteLLM, no network
```
