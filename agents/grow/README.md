# grow

A growth and retention planning agent for a home healthcare operations and marketing team.

It reads a list of patients, assigns each one a segment, ranks who to contact about coming back, lists who to ask for a referral, and drafts the messages. **A person on the team reviews and sends every message.** The agent does not contact anyone.

This is a **demo prototype**, not production software. All sample records are synthetic.

## Safety and consent

- **Drafts only.** Nothing is sent. There is no email, SMS, or WhatsApp connector.
- **Synthetic data only.** The sample file uses fake reference ids (P-1001 and so on). No real names, phone numbers, or clinical records.
- **Consent is a hard gate.** Outreach lists and drafts include only patients with `opted_in=true`. In the sample file, `P-1003` is active and highly satisfied but opted out, so they appear in the segment counts and never in reactivation, referrals, or drafts.
- **Every draft is audited.** Each draft appends one JSON line with inputs, segment, draft text, reason, timestamp, and model.

## Two-minute demo

From the agent folder, with no API key:

```bash
cd agents/grow
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
grow demo
```

`grow demo` loads `samples/patients.json`, segments on 2026-08-22, ranks reactivation, lists referral candidates, and prints template drafts. Add `--out plan.json` to write the JSON plan.

```bash
grow plan samples/patients.json --no-llm --out plan.json
pytest
```

What you should see:

- Four segments: active, lapsing, churned, new.
- `P-1003` listed under excluded (no consent).
- Reactivation headed by `P-1004` (recent lapse, many visits).
- A high-value churned patient (`P-1006`) ranked above a weaker lapsing one.
- One referral candidate: `P-1001` (active, satisfied, opted in).
- `P-1009` is new and highly satisfied, so not asked for a referral yet.

## How segmentation works

All dates are compared to an `as_of` date (today, a `--as-of` flag, or `as_of` in the JSON file). Defaults: **active window 30 days**, **lapse window 90 days**, **new** means 2 or fewer visits, **regular** means 3 or more.

| Segment | Rule |
| --- | --- |
| `new` | Visit count ≤ 2 and last visit within 30 days |
| `active` | Last visit within 30 days, and not new |
| `lapsing` | Regular patient, last visit 31 to 90 days ago |
| `churned` | Everyone else (stale regulars, and infrequent patients whose last visit is older than 30 days) |

Patients are still classified when they have not opted in. That is for the ops picture. **Outreach lists drop them.**

**Reactivation score** (lapsing and churned, opted in only):

`0.40 * recency + 0.35 * frequency + 0.25 * service value`

- Recency decays as days since last visit grow.
- Frequency caps at 12 visits.
- Service value is the highest listed service (for example infusion and post-surgical sit above general or diagnostics).

**Referral candidates:** segment `active`, satisfaction ≥ 4.0, `opted_in=true`. New patients are not asked, even if they left a high score.

The scorer is ordinary Python. It does not call a model. Tests cover it, including the consent gate.

## How this maps to a weekly growth workflow

1. Export a current patient list (or start from `samples/patients.json`).
2. Run `grow plan` (or `grow demo`).
3. Work the ranked reactivation list: highest score first. Lapsing patients are usually closer; a long-gone patient with many high-value visits can still outrank a thin lapse.
4. Hand the referral list to whoever asks happy, recent patients for an introduction.
5. Copy an approved draft into the channel you already use. Edit freely. Do not send a draft that has not been read.
6. Keep the JSONL audit next to the weekly run so you can say who was drafted, why, and with which template or model.

## Patient file

JSON array, or an object with `as_of` and `patients`:

```json
{
  "as_of": "2026-08-22",
  "patients": [
    {
      "id": "P-1001",
      "last_visit": "2026-08-10",
      "visit_count": 8,
      "service_types": ["nursing", "wound_care"],
      "area": "Westfield",
      "satisfaction": 4.6,
      "opted_in": true
    }
  ]
}
```

`satisfaction` is optional, 1.0 to 5.0 when present. `opted_in` is required.

## Any-LLM setup

Drafting goes through [LiteLLM](https://docs.litellm.ai/). If no provider key is set, or you pass `--no-llm`, drafts use local templates. `grow demo` always uses templates.

```bash
export XAI_API_KEY=your-key
export GROW_LLM_MODEL=xai/grok-4.6
grow plan samples/patients.json --out plan.json
```

Other providers work the same way. Set the matching key and point `GROW_LLM_MODEL` at that provider’s model id, for example `gpt-4o-mini` or `anthropic/claude-sonnet-4-5`.

| Env | Role |
| --- | --- |
| `XAI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / others LiteLLM reads | Enables the model path |
| `GROW_LLM_MODEL` | Model id (default `xai/grok-4.6`) |
| `GROW_FORCE_TEMPLATES=1` | Always use templates |

If the model refuses (`refusal` or `content_filter` stop reason), returns empty text, errors, or writes a pushy/clinical draft, the agent stores the template instead and records that reason in the audit log.

Prompts forbid medical claims, diagnoses, treatment promises, and pressure tactics. Templates are short, plain, and easy to decline.

## Tests

```bash
pytest
pytest --cov=grow.segmenting --cov-report=term-missing
```

Tests do not use the network. LiteLLM is mocked. Segmentation has no API key path.

## Layout

```
src/grow/
  models.py       Patient, Segment, ReactivationTarget, ReferralCandidate, GrowthPlan
  segmenting.py   classification, scoring, consent filter
  agent.py        LiteLLM drafts, template fallback
  audit.py        append-only JSONL
  cli.py          grow plan, grow demo
samples/patients.json
tests/
```

Entry point: `grow`. Version: `grow.__version__`.
