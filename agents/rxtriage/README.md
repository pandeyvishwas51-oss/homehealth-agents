# rxtriage

Prescription triage for a home healthcare operations team. Paste a prescription (or point at an image). The tool returns structured medications, the home-deliverable services they imply, and a routing decision: deliver now, needs doctor review, or not deliverable.

This is a **demo prototype**. It is **not** a production clinical system.

## Safety notice

- Decision-support only. A licensed clinician makes every clinical call.
- The tool never auto-approves a clinically risky item. Low extraction confidence, unknown drugs, controlled substances, high-risk medications, and IV/infusion without sign-off all go to **needs doctor review**, never to **deliver now**.
- Synthetic data only. Sample patients are fictional. Do not load real patient names or records into this repo.
- Do not use this for clinical care without independent validation and a licensed clinician in the loop.

Every run writes an append-only audit record (input hash, extracted items, decision, reason, timestamp, model used) to a local JSONL log.

## Two-minute demo (no API key)

```bash
cd agents/rxtriage
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
rxtriage demo
```

`demo` runs six synthetic prescriptions with the offline parser:

| Sample | What it shows |
| --- | --- |
| `samples/01_easy_injection.txt` | IM ceftriaxone -> catalog-matched nurse injection, **deliver now** |
| `samples/02_iv_infusion.txt` | IV vancomycin -> needs nurse plus doctor sign-off, **needs doctor review** |
| `samples/03_unreadable.txt` | Illegible handwriting, **needs doctor review** |
| `samples/04_controlled_drug.txt` | Oxycodone, **needs doctor review** |
| `samples/05_oral_and_lab.txt` | Oral amoxicillin plus a CBC draw, **deliver now** |
| `samples/06_unknown_and_chemo.txt` | Unknown drug -> review; cisplatin chemo -> **not deliverable** |

Triage one file or a pasted string:

```bash
rxtriage run samples/01_easy_injection.txt
rxtriage run "Ceftriaxone 1 g IM once daily for 5 days"
rxtriage run samples/02_iv_infusion.txt --json
```

Audit log default: `~/.rxtriage/audit.jsonl`. Override with `RXTRIAGE_AUDIT_LOG` or `--audit-log`.

## How the catalog works

`src/rxtriage/service_catalog.json` is editable config, not hardcoded ops logic. It lists:

- Home-deliverable services (IM injection, SQ injection, IV infusion, lab draw, oral drop-off, chemo which is explicitly not home-deliverable).
- Constraints (nurse visit, prior doctor sign-off, infusion-center referral).
- Known medications, aliases, and risk class (`low`, `high`, `controlled`).

The decision engine in `triage.py` is deterministic and has no API key. It matches each extracted item to the catalog, then applies a narrow allow-list for **deliver now**. Anything else is review or not deliverable. Change visit rules by editing the JSON and re-running; you do not need to change Python for a new service line.

Pass a different file with `--catalog path/to/service_catalog.json`.

## How this maps to a home healthcare ops workflow

1. A coordinator pastes discharge text or photographs a paper Rx.
2. Extraction fills a strict schema: name, strength, route, frequency, implied service, confidence.
3. The catalog maps that implied service to a visit type (nurse injection, home infusion, phlebotomy, courier drop-off).
4. Clear, low-risk, catalog-matched work can be scheduled. Everything else lands in a doctor review queue. Chemo and other non-home rows are blocked.
5. The JSONL audit file is the compliance trail: what was read, what was decided, why, which model ran, and when.

The prototype stops there. Scheduling, eMAR, and pharmacy fulfillment are out of scope.

## Any-LLM setup (images and live extraction)

Default provider is SpaceXAI (xAI), via LiteLLM.

```bash
export XAI_API_KEY=...          # from https://console.x.ai
export RXTRIAGE_MODEL=xai/grok-4.6
rxtriage run path/to/prescription.jpg
```

Grok 4.6 is vision-capable, so handwritten Rx photos work when a key is set. If no key is set, the CLI stays on the offline text parser so `rxtriage demo` always runs.

LiteLLM accepts other providers the same way:

```bash
export OPENAI_API_KEY=...
export RXTRIAGE_MODEL=openai/gpt-4o

export ANTHROPIC_API_KEY=...
export RXTRIAGE_MODEL=anthropic/claude-sonnet-4-5
```

A model refusal or content-filter stop is treated as unreadable and routed to doctor review. Dummy test keys look like `sk-test-dummy-not-real`. Never commit a real secret.

## Optional rxsafety engine

If the `rxsafety` package is installed and enabled (`RXTRIAGE_RXSAFETY=1`
or `rxtriage run ... --rxsafety`), triage asks the engine for a cited
card per medication: boxed warning, interactions, recalls, and
home-care suitability. That signal can only escalate (nurse-supervised,
clinician review, or not deliverable). It never auto-approves a case
the static catalog would have held. Pass `--meds ibuprofen,warfarin` to
check interactions against a current list.

If `rxsafety` is missing or disabled, this agent is unchanged.

Install the engine from this repo:

```bash
pip install -e ../../engine/rxsafety
export RXTRIAGE_RXSAFETY=1
rxtriage run samples/05_oral_and_lab.txt --rxsafety
```

rxsafety is information tooling, not a medical device.

## Tests

```bash
pytest
```

`triage.py` and `catalog.py` are covered with fixtures. The LiteLLM layer is mocked. Tests do not call the network.

## Layout

```
src/rxtriage/
  models.py      RxItem, ServiceMatch, TriageDecision, TriageReport
  extract.py     LiteLLM extraction; offline fallback; refusal handling
  catalog.py     load and query service_catalog.json
  triage.py      deterministic decision engine
  audit.py       append-only JSONL audit log
  pipeline.py    extract -> match -> decide -> audit -> report
  cli.py         rxtriage run | rxtriage demo
  service_catalog.json
samples/         six synthetic prescriptions
tests/
```
