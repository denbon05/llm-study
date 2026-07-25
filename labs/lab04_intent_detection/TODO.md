# Intent Detection — Independent Work

Build a Python **intent detector**: structured signals from a user message **before** any agent acts (**classify first, act second**). Stack: **Pydantic schema** + Shared Client (or a thin direct-API wrapper with the same telemetry).

## Telemetry (every call)

`model`, `prompt`, `response`, `latency`, `token_usage`, `cost` (real $ / published rates × tokens — not “$0 because free pool”). Compare in Python only.

```python
client.generate(model="gemini/gemini-2.5-flash", prompt=prompt, schema=IntentSchema)
```

## Steps

1. **System prompt** — domain, forbid chat/markdown/commentary, 1–2 **JSON** few-shots. Classifier ≠ chatbot.
2. **Schema (≥5 fields)** — required: `business_need` (enum, 5–7 values), `business_need_text` (not a copy of the enum). Add ≥3 of: `urgency`, `sentiment`, `language`, `contains_question`, `need_human_escalation`, `mentions_competitor`, `prompt_injection`. All required.
3. **Compare ≥3 backends** on `test_cases.json` (5–10 varied messages). Prefer billed/credit-backed paths (Gemini, Groq, studio hubs, paid gateways). Free shared pools are OK for schema smoke tests, not for ranking latency/cost. Direct SDK if LiteLLM lacks the host; keep evaluator shape the same.

| Model | need% | text OK | schema% | avg lat | avg $ | max_tok | Notes |
|-------|-------|---------|---------|---------|-------|---------|-------|
| … | | | | | | | |

4. **`max_tokens`** — start `200`; bump +`100` only on **truncated** JSON (`{`… incomplete). Don’t bump empty/non-JSON. Record min working value per model.

## Acceptance

- 5+ messages; valid `IntentSchema` every time; `business_need` ≥4/5 per model; text adds detail.
- Report: comparison table + `max_tokens`; note proxy/free-pool caveats if any.
