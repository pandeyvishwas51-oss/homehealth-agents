# Architecture

An open suite of operations agents for a home-healthcare provider network. Five
agents cover the operational path a network runs every day: intake and triage,
dispatch, workforce, visit documentation, and growth. They share one design so
the suite reads as a single system rather than five disconnected scripts.

This document explains how the agents are built, the safety model, how the model
layer works, and what the suite deliberately does not do.

## Design goals

1. **The auditable part runs with no API key.** Every agent has a deterministic
   core that does the real work and is fully tested offline. The language model
   is an optional layer for the judgment calls, never the thing that decides
   whether a patient is billed or a message is sent.
2. **A human owns every clinical and every send decision.** The agents remove the
   waiting, not the judgment. They clear the obvious cases and escalate the rest
   with a written reason.
3. **Every decision is logged.** Each agent writes an audit record for what it
   recommended and why, so the output is reviewable after the fact.
4. **The model is swappable.** The model layer goes through one provider-agnostic
   interface, so the operator picks the model and controls cost, and can run a
   local model if data residency requires it.
5. **Synthetic data only.** These are prototypes. They ship with synthetic
   samples and touch no real patient data.

## The shared shape of an agent

Every agent is the same three parts:

```
  input (synthetic sample or CLI arg)
        |
        v
  deterministic core  ->  the rules, checks, scoring, and matching.
        |                 Pure functions, fully unit tested, no network.
        v
  optional model layer ->  litellm call for the judgment or drafting step.
        |                  Skipped entirely when no key is present.
        v
  decision + audit record  ->  a clear recommendation, plus escalate/hold
                               when the case is risky, ambiguous, or unreadable.
```

- **Deterministic core.** The part that must be correct and explainable. It runs
  the parsing, the eligibility and credential checks, the scoring, and the
  matching. It has no side effects and no network calls, which is why it can be
  tested exhaustively, including with property-based tests for the parsing paths.
- **Optional model layer.** Where a real judgment or a natural-language draft
  helps, the agent calls a model through `litellm` behind a single function.
  With no credentials the agent still runs its full deterministic path and the
  demo works offline. The model never has the last word on a sensitive action.
- **Audit record.** Every run appends a structured record: the input summary, the
  recommendation, the reasons, and the confidence or the escalation flag. This is
  the compliance surface, built in from the start rather than bolted on.

## The safety model (human in the loop)

The suite never auto-approves a clinical or an outbound action. The rule across
every agent:

- **Clear and low risk** -> the agent clears it and records why.
- **Risky, ambiguous, or unreadable** -> the agent escalates to a person with a
  written summary, and nothing happens until the person acts.
- **Anything outbound** (a patient message) -> drafted only, held for a person to
  review and send.

This is what makes the agents decision support rather than automation. They point
the human's attention at the cases that actually need judgment.

## The agents

| Agent | The problem | What it does | The judgment it escalates |
|---|---|---|---|
| **rxtriage** | Prescriptions are hand-reviewed to decide which services can be delivered at home | Parses each script, infers route and implied service, scores risk, and clears the safe ones | High-risk medications and unreadable scripts go to a clinician |
| **dispatch** | Providers are matched to visits by hand and multi-provider visits fall out of sync | Scores each provider by skill, location, and availability; recommends the best fit and explains the rejects | Nothing is booked without an ops confirmation |
| **workforce** | Credentials, utilization, and burnout are tracked in spreadsheets | Plans coverage against forecast demand and flags understaffing, credential expiry, and burnout signals | Staffing changes are proposed, not applied |
| **carenote** | Visit notes are handwritten and lost | Turns rough visit notes into a structured record and drafts the follow-up | The record is unsigned until a clinician reviews it; the tool states no diagnosis |
| **grow** | Reactivation and referral are ad hoc | Segments patients and drafts reactivation and referral outreach, ranked by likely value | Drafts only; a patient with no consent is excluded from all outreach |

Each agent lives in `agents/<name>/` with its own package, tests, synthetic
samples, and a `demo` command that runs the full path offline.

### rxtriage (intake and triage)
The deterministic core parses a prescription line into a medication name, route,
strength, and frequency, and infers the implied home service (an injection, an
infusion, a lab draw, or none). It scores risk from the route and the medication,
and it marks low-confidence or illegible lines. Clean, low-risk lines are cleared;
high-risk or unreadable ones are sent to a clinician. The model layer, when
present, helps read a messier free-text script; the deterministic parser is the
fallback and the thing under test.

### dispatch (matching and dispatch)
The core scores each candidate provider against a visit request on skill match,
travel feasibility within the window, and availability, and it detects conflicts
(a double-booking, a lapsed license, a window too short). It returns the best
recommendation and, importantly, the concrete reason each other provider was
rejected. Credential compliance and conflict detection are part of the core, not
a later add-on.

### workforce (scheduling and retention)
The core computes coverage per area and time block against forecast demand, calls
out understaffed and overstaffed blocks in hours, and raises credential-expiry and
burnout signals from utilization. It is how a small operations team can reason
about a large provider network without a spreadsheet per question.

### carenote (visit documentation and follow-up)
The core turns rough visit notes into a structured record and drafts a follow-up
and a post-visit check-in. The record is explicitly marked unsigned until a
clinician reviews it, and the tool never states a diagnosis. It exists so a visit
leaves a structured record instead of a note that disappears.

### grow (growth and retention)
The core segments patients into active, lapsing, churned, and new, ranks a
reactivation list by likely value, and drafts outreach. Consent gating is in the
core: a patient who has not opted in is excluded from every draft. The output is
always a draft for a person to send.

## The model layer in detail

- One function per agent wraps the model call and goes through `litellm`, so the
  provider and model are set by environment, not hard-coded. OpenAI, Anthropic,
  Gemini, or a local model are all a config change.
- Calls are bounded and short. With no credentials the call is skipped and the
  deterministic path produces the result, which is why the test suite and the
  demos need no network.
- The model is used for reading messy input and for drafting language, not for
  the final call on a sensitive action. That call is either a deterministic rule
  or a human.

## Testing

Each agent's deterministic core is unit tested, and the parsing-heavy paths
(rxtriage in particular) carry property-based tests so the parser is checked
against generated input, not only fixed examples. The model layer is tested with
the model call mocked, including its failure and refusal paths, so a model error
degrades to a safe, logged outcome rather than a crash. No test touches the
network.

## rxsafety engine

`engine/rxsafety/` is a self-healing drug-safety knowledge engine that
sits under `rxtriage`. It is a separate installable package
(`requires-python >= 3.11`) so the agent still runs if the engine is
absent.

This is information tooling, not a medical device. It is not for
clinical use without validation. Every fact cites a public FDA or NIH
source. A clinician makes the call. The engine stores no patient
records.

### Source adapters

Each adapter implements `fetch(identifier) -> RawSource`. Replay is the
default: recorded JSON under `src/rxsafety/fixtures/<source>/<drug>.json`
for warfarin, ibuprofen, insulin, amoxicillin, methotrexate, and
vancomycin. Live HTTP is gated behind `--live` / `RXSAFETY_LIVE=1`.

- **RxNorm / RxNav** (`rxcui.json`, `approximateTerm.json`) normalizes a
  name to an RxCUI.
- **openFDA drug label** supplies free-text sections (`boxed_warning`,
  `contraindications`, `drug_interactions`, `warnings`,
  `dosage_and_administration`) plus `openfda` identifiers.
- **openFDA enforcement** supplies recall `classification`, `status`,
  and `reason_for_recall`.

### Config-driven extractors

Structured fields go through a `FieldExtractor` whose config says where
the field lives in the raw JSON (`json_key` or `json_path`, plus
aliases). Each extractor has `locate(raw) -> value` and a `contract`
(type, required-non-empty, allowed values). Messy judgments (interaction
severity, home-care suitability) go through one optional LiteLLM
function with a keyword/rule fallback. The model may raise caution and
write an explanation; it never overrides a deterministic safety flag
downward.

The result is a `DrugSafetyCard`: RxCUI, boxed warning, contraindications,
interactions, administration, home-care suitability, recalls, per-field
confidence, and a `knowledge_version` hash over the inputs and extractor
versions. Every fact carries a `cite`.

Home-care suitability is the field `rxtriage` cares about:
`home_ok`, `nurse_supervised`, `clinician_only`, or `not_home`.

### Self-heal loop (detect -> repair -> validate -> swap)

Sources change shape. The engine treats that as a first-class event.

1. **Detect.** `health_check(source, extractors, canary_raw)` runs every
   extractor against a known-good canary (warfarin, with golden
   expectations such as a non-empty boxed warning and at least one
   interaction). A field is BROKEN when the contract fails, the golden
   value is missing, the type is wrong, or confidence collapses.
2. **Repair.** `repair` re-inspects the raw payload, scores keys by
   content match against the last known-good preview and a semantic
   signature, and proposes a new `FieldExtractor` config. An optional
   model path can name the section; the shipped path does not need a key.
3. **Validate.** The proposal is run against the same golden
   expectations. Failure escalates. A bad extractor is never swapped in.
4. **Swap.** A passing repair is versioned in the file-backed store, the
   old locator is kept as an alias, and the live table is hot-swapped.
   Every repair writes an audit record (broken field, old config, new
   config, evidence, timestamp, version).

The demo fixture `fixtures/variants/openfda_label_variant.json` is a
real warfarin label with `drug_interactions` renamed to
`interactions_with_other_medicines`. `rxsafety heal-demo` runs the full
cycle offline.

### Versioned store and audit

`store.py` keeps cards, extractor configs, and heal records under a
local data dir (`RXSAFETY_DATA_DIR` or `~/.rxsafety`). No external
database. `audit.py` appends every fetch, extract, and heal to JSONL
with source citations and timestamps. That is the compliance surface.

### How it powers rxtriage

`rxtriage` depends on rxsafety only as an extra (`pip install` the
engine, then set `RXTRIAGE_RXSAFETY=1` or pass `--rxsafety`). When the
engine is installed and enabled, the pipeline looks up a card for each
parsed medication and folds in home-care suitability, boxed warnings,
and major interactions against an optional current-med list. The overlay
is conservative: it can escalate to nurse-supervised, clinician review,
or not-deliverable; it never auto-approves a case the static catalog
would have held. If the engine is missing or disabled, `rxtriage`
behavior is unchanged.

### Live vs replay

Replay is the default for tests, demos, and CI. Live fetch is explicit.
The web console and CLI both default to fixtures.

### Honest limits

Public labels are incomplete, sometimes OTC-shaped, and not a substitute
for a current professional monograph. Interaction lists are extracted
from free text and will miss partners. Home-care suitability is a
routing hint, not a care plan. Recalls are a recent slice, not a full
history. The healer repairs locator drift, not clinical meaning.

## Honest limits

- These are prototypes on synthetic data. Real use needs the licensed data
  sources (identity and credential verification, the service catalog) plugged in
  behind the same interfaces, and a signed data and consent scope.
- The agents are decision support. They are designed to clear the obvious and
  escalate the rest, not to replace the clinician or the operations lead.
- The forecasts and scores in the demos are illustrative on synthetic data, not
  benchmarked claims.

## Running it

Each agent is independently installable:

```
cd agents/<name>
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
<name> demo        # runs the full path on synthetic data, no key needed
```

Set a model provider and key in the environment to enable the optional model
layer; without one, the deterministic path and the demos still run.
