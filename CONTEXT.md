# Context

Domain vocabulary for this repo (LLM labs / homework helpers).

## Glossary

**Intent Detector** — a classifier that turns a user message into structured signals (intent / business need, urgency, sentiment, …) before any agent or help-desk workflow acts. Pattern: classify first, act second. Not a chat bot: it does not reply to the user.

**Shared Client** — the LiteLLM wrapper under `labs/shared/` (installed as top-level package `shared`) that labs call for LLM completions (model id, prompts, optional structured schema). The seam for swapping providers without changing lab logic. Inference knobs exposed for now: `temperature`, `max_tokens`.

**Lab packages** — each lab is an importable package under `labs/` with a valid name (`lab01_…`, `lab04_intent_detection`, …). Run with `uv run python -m labNN_….module`. Flat sibling imports and `sys.path` hacks are avoided.

**GenerateResult** — the Shared Client return type: parsed `output` (schema instance or text) plus call telemetry (`latency`, `token_usage`, `cost`). Labs must not re-parse LiteLLM usage/cost themselves.
