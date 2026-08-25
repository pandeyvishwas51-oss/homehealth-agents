# carenote

Decision-support documentation for a home healthcare visit. You hand it a
provider's rough notes. It fills a structured visit record, flags missing
required fields and out-of-range vitals, and drafts a follow-up list plus a
short post-visit check-in for the patient or caregiver.

This is a demo prototype. It is not a production charting
system. It never finalizes a medical record and it never sends a message.
A licensed clinician reviews and signs every record and every check-in.

All patient labels, notes, vitals, and medications in `samples/` are
invented. There are no real names or records.

## Two-minute demo

```bash
cd agents/carenote
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
carenote demo
carenote draft samples/visit_injection.json --no-llm
```

`carenote demo` runs four synthetic visits. It does not need an API key.
Each run appends a line to `.carenote_audit.jsonl`.

The four samples:

- `visit_injection.json` - complete injection visit with structured vitals and meds
- `visit_wound_missing.json` - wound care missing the required wound site
- `visit_vitals_high.json` - vitals check with blood pressure outside the band
- `visit_notes_parse.json` - skilled nursing visit with vitals only in free text

## Safety

- Draft only. `status` is always `unsigned`. A record is not valid until a
  licensed clinician reviews and signs it.
- The agent does not state a diagnosis and does not change a prescription.
  Out-of-range vitals are review flags, not findings.
- Structuring is local and deterministic. No key, no network.
- Every draft writes an audit record: inputs, draft, reason, timestamp, and
  model name (or `template` when no model ran).
- Sample data is fake. Do not load a live chart into this prototype.
- The check-in message is a draft. Nothing is sent from this tool.

## How fields and flags work

`structure.py` does the charting work. It never calls a model.

**Intake.** A `Visit` needs a synthetic patient label (`Patient-A12`, never a
real name), a service, a provider role, and rough notes. Vitals, medications,
wound site, specimens, and a follow-up hint are optional structured inputs.

**Services and required fields.**

| Service          | Extra required fields                                      |
| ---------------- | ---------------------------------------------------------- |
| injection        | medications, heart rate, systolic BP                       |
| infusion         | medications, heart rate, systolic BP, temperature          |
| wound_care       | wound site, temperature                                    |
| blood_draw       | specimens                                                  |
| vitals           | temperature, systolic BP, diastolic BP, heart rate         |
| skilled_nursing  | temperature, systolic BP, heart rate                       |

Missing required fields become `missing_required` flags. The visit still
drafts. The clinician fills the gap before sign-off.

**Vitals parsing.** If structured vitals are present they win. Empty fields
are filled from the notes using known tokens (`BP 122/80`, `HR 76`,
`temp 98.6 F`, `SpO2 97%`, `RR 16`, `glucose 110`). Last match wins. Celsius
values are converted to Fahrenheit. This is pattern matching, not NLP.

**Range flags.** Inclusive bands, overridable in code. A value strictly
outside the band is `out_of_range`. The flag asks for review. It does not
name a condition.

| Field            | Default band   |
| ---------------- | -------------- |
| temperature_f    | 96.0-100.4 F   |
| systolic_mmhg    | 90-140 mmHg    |
| diastolic_mmhg   | 60-90 mmHg     |
| heart_rate_bpm   | 50-100 bpm     |
| respiratory_rate | 12-20 /min     |
| spo2_percent     | 92-100 %       |
| blood_glucose_mgdl | 70-180 mg/dL |

## How this maps to a home visit workflow

1. Intake: the provider finishes the visit and dumps rough notes (phone or
   paper). Optional vitals and meds go in structured fields when they have
   them.
2. Structure: known fields are parsed, the service's required list is
   checked, and out-of-range vitals are flagged.
3. Draft: a visit summary (what was done, observations, follow-up) and a
   short check-in for the patient or caregiver.
4. Review: a clinician reads the flags, edits the draft, and signs in the
   real chart. Only then is it a record.
5. Send: if they approve the check-in, a human (or a later product) sends it.
   This prototype stops at the draft.

Swap the JSON intake for an export from the visit app when you connect
this to a live chart. Keep the sign-off step.

## Any-LLM drafts

Structuring never calls a model. The wording layer uses
[LiteLLM](https://docs.litellm.ai/) when a key is present.

Default is SpaceXAI / xAI Grok:

```bash
export XAI_API_KEY=...          # from https://console.x.ai
# optional
export CARENOTE_MODEL=xai/grok-4.6
carenote draft samples/visit_injection.json
```

Other keys work through LiteLLM:

- `OPENAI_API_KEY` (default model `gpt-4o-mini`)
- `ANTHROPIC_API_KEY` (default model `anthropic/claude-3-5-sonnet-latest`)

If no key is set, the call fails, the model returns a refusal /
`content_filter` stop reason, or the draft fails a safety check (diagnosis
or prescription language), the summary falls back to the template
paragraphs. `--no-llm` forces that path.

## CLI

```
carenote draft VISIT.json [--json] [--no-llm] [--model MODEL] [--audit PATH]
carenote demo [--json] [--audit PATH]
```

## Layout

```
src/carenote/
  models.py      Visit, Vitals, VisitRecord, ReviewFlag, FollowUp
  structure.py   parsing, required fields, vital bands (no I/O)
  agent.py       LiteLLM draft, guarded degrade
  audit.py       append-only JSONL
  cli.py         carenote draft / carenote demo
samples/         synthetic visits (complete, missing field, out-of-range)
tests/           structure coverage, mocked LiteLLM, no network
```
