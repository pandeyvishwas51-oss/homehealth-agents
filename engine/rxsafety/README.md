# rxsafety

A self-healing drug-safety knowledge engine. It reads public FDA and NIH
data, extracts cited safety facts, and repairs its own extractors when a
source changes shape. `rxtriage` can use it as an optional live layer on
top of its static catalog.

This is **information tooling, not a medical device**. It is **not** for
clinical use without independent validation. Every fact cites a public
source. A clinician makes the call; the engine informs and escalates.
No PHI and no patient records are stored.

## Sources (free, keyless)

| Source | What it gives | Endpoint |
| --- | --- | --- |
| RxNorm / RxNav | Name to RxCUI, plus fuzzy `approximateTerm` | `https://rxnav.nlm.nih.gov/REST/rxcui.json?name=` |
| openFDA drug label | Boxed warning, contraindications, interactions, dosage | `https://api.fda.gov/drug/label.json` |
| openFDA enforcement | Recall class, status, reason | `https://api.fda.gov/drug/enforcement.json` |

Recorded fixtures for warfarin, ibuprofen, insulin, amoxicillin,
methotrexate, and vancomycin live under `src/rxsafety/fixtures/`. Tests
and demos replay those files. Nothing hits the network unless you pass
`--live` or set `RXSAFETY_LIVE=1`.

## Two-minute demo (no API key, no network)

```bash
cd engine/rxsafety
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
rxsafety demo
rxsafety heal-demo
rxsafety card warfarin
rxsafety triage samples/triage_warfarin.json
rxsafety health
rxsafety serve   # console at http://127.0.0.1:8000
```

`demo` prints a home-care routing card for each fixture drug, with
source URLs. `heal-demo` injects a warfarin label where
`drug_interactions` was renamed, detects the break, re-derives the
locator, validates against golden expectations, and hot-swaps the
extractor.

## Self-heal loop

1. **Detect.** `health_check` runs each `FieldExtractor` against a known
   canary (warfarin) and flags a field BROKEN when the contract or the
   golden expectation fails.
2. **Repair.** `repair` walks the raw JSON, scores keys by content match
   against the last known-good preview and a semantic signature, and
   proposes a new locator.
3. **Validate.** The proposal must pass the same golden checks. If it
   does not, the engine escalates to a human and does not ship the
   change.
4. **Swap.** A passing repair is versioned in the file-backed store and
   hot-swapped. The old locator is kept as an alias so prior payloads
   still work.

The optional model layer can suggest a locator. It is not required. The
shipped demo is deterministic.

## Safety rules

- Public regulatory and clinical data only (FDA, NIH).
- Every extracted fact carries a `cite` (`source`, `url`, `section`,
  `retrieved_at`).
- The model, when present, explains and grades. It never lowers a
  deterministic safety floor.
- A clinician owns the decision.

## API

- `GET /api/rxsafety/drug/{name}`
- `POST /api/rxsafety/triage`
- `GET /api/rxsafety/health`
- `POST /api/rxsafety/demo/heal` (`?stream=true` for SSE)

## Layout

```
src/rxsafety/
  sources/     RxNorm, openFDA label, openFDA enforcement
  extract/     FieldExtractor, card builder, judgment fallback
  heal/        health_check, repair, golden, heal-demo
  store.py     versioned cards + extractor configs
  audit.py     append-only JSONL
  engine.py    public facade
  api.py       FastAPI
  cli.py       rxsafety card | triage | demo | heal-demo | health | serve
  web/         lookup / self-heal / health console
  fixtures/    recorded public responses
  golden/      canary expectations
```
