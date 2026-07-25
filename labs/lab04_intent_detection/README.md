# Intent detection bakeoff (lab 04)

Classify TaskFlow support tickets with a Pydantic `IntentSchema`, then compare
Gemini (`gemini-3.1-flash-lite`) and two OpenRouter free models via the shared
LiteLLM client. The bakeoff sleeps between calls, backs off on 429s, and writes
`results/latest.json`.

## Setup

In the repo root `.env`:

```env
GEMINI_API_KEY=...
OPENROUTER_API_KEY=...
```

## Run

```bash
uv run python -m lab04_intent_detection.bakeoff
```

## Layout

| File | Role |
|------|------|
| `schema.py` | `IntentSchema` + enums |
| `prompts.py` | classifier system prompt + few-shots |
| `test_cases.json` | messages + hard-score expectations |
| `evaluator.py` | scoring + comparison / JSON report |
| `bakeoff.py` | runnable entry |
| `results/latest.json` | overwritten each run |
| `TODO.md` | assignment text |

Shared helpers: `shared.client`, `shared.logging`.
