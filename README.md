# Home-healthcare operations agents

An open set of operations agents for a home-healthcare provider network.
The five tools cover intake and triage, visit dispatch, workforce planning,
visit documentation, and growth and retention.

Each agent is a deterministic, fully-tested core plus an optional any-LLM
layer (LiteLLM), a CLI, synthetic sample data, an append-only audit log,
and a human in the loop on every clinical or send decision.

`engine/rxsafety` is the drug-safety knowledge engine under `rxtriage`:
public FDA/NIH data, cited facts, and a self-heal loop that repairs
extractors when a source changes. It is optional. `rxtriage` falls back
to its static catalog when the engine is absent.

[ARCHITECTURE.md](ARCHITECTURE.md) explains how the agents are built, the
safety model, and what the suite deliberately does not do.

## Agents

| Agent | Problem | Run |
| --- | --- | --- |
| [rxtriage](agents/rxtriage) | Turn a prescription into a home-deliverable routing decision | `cd agents/rxtriage && rxtriage demo` |
| [rxsafety](engine/rxsafety) | Cited drug-safety cards plus a self-heal loop for extractor drift | `cd engine/rxsafety && rxsafety demo` |
| [dispatch](agents/dispatch) | Rank who to send to a home visit, including multi-skill teams | `cd agents/dispatch && dispatch demo` |
| [workforce](agents/workforce) | Report coverage gaps, credential risk, and wellbeing flags | `cd agents/workforce && workforce demo` |
| [carenote](agents/carenote) | Structure visit notes, flag gaps, and draft a post-visit check-in | `cd agents/carenote && carenote demo` |
| [grow](agents/grow) | Segment patients and draft reactivation or referral messages | `cd agents/grow && grow demo` |

## Design principles

The deterministic core runs with no API key. The model layer is optional
and swappable. Every decision writes an audit trail. A human approves the
judgment calls: clinical routing, dispatch confirmation, chart sign-off,
and every outbound message.

## Synthetic data

All names, visits, licenses, and messages in `samples/` are invented.
The sample clinic name in drafts is Meadowview Home Care. Do not load
real patient or staff records into this repository.

## Setup

Each agent is its own Python package (`requires-python >= 3.11`). From
the agent folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Demos run offline. Set a provider key only if you want the optional
LiteLLM wording or vision path. Dummy test keys look like
`sk-test-dummy-not-real`. Never commit a real secret.
