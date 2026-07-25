"""Intent detection bakeoff — run test cases across multiple LLM providers.

Classify first, act second: this script only classifies. A later agent would
use IntentSchema to route / escalate / auto-reply.

Run from repo root:
    uv run python -m lab04_intent_detection.bakeoff

Needs API keys in root `.env` (LiteLLM reads them):
    GEMINI_API_KEY, OPENROUTER_API_KEY
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from litellm.exceptions import RateLimitError
from shared.client import generate
from shared.logging import setup_logging

from lab04_intent_detection import prompts
from lab04_intent_detection.evaluator import (
    ModelSummary,
    print_comparison,
    save_latest_json,
    score_case,
)
from lab04_intent_detection.schema import IntentSchema

setup_logging()
logger = logging.getLogger(__name__)

# --- knobs to edit -------------------------------------------------------

# Pragmatic free-tier set: Gemini + two quieter OpenRouter :free models.
# OpenRouter free catalog rotates — if a model 404s "unavailable for free",
# swap the id (see https://openrouter.ai/models?q=free).
MODELS = [
    "gemini/gemini-3.1-flash-lite",
    "openrouter/openai/gpt-oss-20b:free",
    "openrouter/google/gemma-4-26b-a4b-it:free",
]

# Homework step 4: start low; bump if JSON comes back truncated.
START_MAX_TOKENS = 200
MAX_TOKENS_CAP = 500
MAX_TOKENS_STEP = 100

TEMPERATURE = 0.0  # classifiers want deterministic labels

# Free-tier pacing: pause between calls so we stay under RPM limits.
SLEEP_BETWEEN_CALLS_SEC = 5.0
# On 429: one cooldown + one retry. A second 429 abandons the whole model
# (upstream free pools often stay hot — more sleeps just waste time).
SLEEP_ON_429_SEC = 60.0
MAX_429_ATTEMPTS = 2

# Free-tier: run a random subset, but the same subset for every model so the
# bakeoff comparison stays fair within one run.
CASES_PER_MODEL = 5

# ------------------------------------------------------------------------------

TEST_CASES_PATH = Path(__file__).resolve().parent / "test_cases.json"
RESULTS_LATEST_PATH = Path(__file__).resolve().parent / "results" / "latest.json"


def load_cases(path: Path) -> list[dict]:
    logger.info("Loading test cases from %s", path)
    cases = json.loads(path.read_text(encoding="utf-8"))
    logger.info("Loaded %d cases", len(cases))
    return cases


def _looks_like_truncated_json(exc: json.JSONDecodeError) -> bool:
    """True when more output tokens might complete a cut-off JSON object.

    Empty / key=value / markdown fail parse too, but never started an object.
    """
    return (exc.doc or "").lstrip().startswith("{")


def classify_with_retry(model: str, message: str, max_tokens: int):
    """Call Shared Client with two different retry policies:

    - RateLimitError (429): sleep once, retry same max_tokens; 2nd 429 fails.
    - JSONDecodeError on truncated JSON object: bump max_tokens and retry.
    - JSONDecodeError on empty/wrong shape, or ValidationError: fail immediately.
    - Anything else: fail immediately (auth, bad model id, …).
    """
    tokens = max_tokens
    rate_limit_attempts = 0

    while tokens <= MAX_TOKENS_CAP:
        try:
            result = generate(
                model=model,
                system_prompt=prompts.SYSTEM_PROMPT,
                user_prompt=prompts.user_prompt_for(message),
                schema=IntentSchema,
                temperature=TEMPERATURE,
                max_tokens=tokens,
            )
            return result, tokens
        except RateLimitError as exc:
            rate_limit_attempts += 1
            if rate_limit_attempts >= MAX_429_ATTEMPTS:
                # Second persistent 429 on this call — stop hammering upstream.
                raise
            logger.warning(
                "rate limited model=%s attempt=%s/%s (%s) — sleeping %.0fs",
                model,
                rate_limit_attempts,
                MAX_429_ATTEMPTS,
                exc,
                SLEEP_ON_429_SEC,
            )
            time.sleep(SLEEP_ON_429_SEC)
        except json.JSONDecodeError as exc:
            if not _looks_like_truncated_json(exc):
                logger.warning(
                    "JSON parse failed model=%s max_tokens=%s (%s) "
                    "— not truncated JSON, not bumping",
                    model,
                    tokens,
                    exc,
                )
                raise
            next_tokens = tokens + MAX_TOKENS_STEP
            if next_tokens > MAX_TOKENS_CAP:
                logger.warning(
                    "truncated JSON but max_tokens cap=%s reached model=%s (%s)",
                    MAX_TOKENS_CAP,
                    model,
                    exc,
                )
                raise
            logger.info(
                "increasing max_tokens %s → %s model=%s (truncated JSON: %s)",
                tokens,
                next_tokens,
                model,
                exc,
            )
            tokens = next_tokens

    raise RuntimeError(f"exhausted max_tokens retries for {model}")


def run_bakeoff() -> list[ModelSummary]:
    load_dotenv()  # root .env — API keys for LiteLLM
    cases = load_cases(TEST_CASES_PATH)
    selected = random.sample(cases, min(CASES_PER_MODEL, len(cases)))
    logger.info(
        "Selected %d cases for this run (same set for all models): %s",
        len(selected),
        [case["id"] for case in selected],
    )
    # TODO: add answer relevance to the summaries
    summaries: list[ModelSummary] = []

    for model in MODELS:
        logger.info("=== Model %s ===", model)
        summary = ModelSummary(model=model, max_tokens=START_MAX_TOKENS)
        working_max = START_MAX_TOKENS

        for index, case in enumerate(selected):

            case_id = case["id"]
            logger.info("Case %s", case_id)
            try:
                result, used_tokens = classify_with_retry(
                    model, case["message"], working_max
                )
                working_max = max(working_max, used_tokens)
                summary.max_tokens = working_max
                scored = score_case(
                    case_id,
                    case["expected"],
                    result.output,
                    latency=result.latency,
                    cost=result.cost,
                    token_usage=result.token_usage,
                )
                # Soft-report: show text / urgency / sentiment for your eyes.
                if scored.predicted:
                    logger.info(
                        "soft case=%s urgency=%s sentiment=%s text=%s",
                        case_id,
                        scored.predicted.get("urgency"),
                        scored.predicted.get("sentiment"),
                        scored.predicted.get("business_need_text"),
                    )
            except RateLimitError as exc:
                # classify_with_retry already saw MAX_429_ATTEMPTS 429s in a row.
                logger.error(
                    "Abandoning model %s after %s consecutive 429s (%s): %s",
                    model,
                    MAX_429_ATTEMPTS,
                    case_id,
                    exc,
                )
                summary.scores.append(
                    score_case(
                        case_id,
                        case["expected"],
                        None,
                        latency=0.0,
                        cost=0.0,
                        token_usage={},
                        error=str(exc),
                    )
                )
                skip_msg = (
                    f"skipped: model abandoned after "
                    f"{MAX_429_ATTEMPTS} consecutive 429s"
                )
                for skipped in selected[index + 1 :]:
                    summary.scores.append(
                        score_case(
                            skipped["id"],
                            skipped["expected"],
                            None,
                            latency=0.0,
                            cost=0.0,
                            token_usage={},
                            error=skip_msg,
                        )
                    )
                break
            except Exception as exc:
                logger.error(
                    "Case %s failed on %s: %s",
                    case_id,
                    model,
                    exc,
                )
                scored = score_case(
                    case_id,
                    case["expected"],
                    None,
                    latency=0.0,
                    cost=0.0,
                    token_usage={},
                    error=str(exc),
                )

            summary.scores.append(scored)

            # Pace free-tier providers (RPM).
            logger.info(
                "sleeping %.1fs before next call (free-tier throttle)",
                SLEEP_BETWEEN_CALLS_SEC,
            )
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)

        summaries.append(summary)

    return summaries


def main() -> None:
    logger.info("Starting intent detection bakeoff")
    summaries = run_bakeoff()
    print_comparison(summaries)
    save_latest_json(summaries, RESULTS_LATEST_PATH)
    logger.info("Bakeoff finished")


if __name__ == "__main__":
    main()

# Latest
# Model                                                 need%  schema%  avg lat      avg $  max_tok
# -------------------------------------------------------------------------------------------------
# gemini/gemini-3.1-flash-lite                          80.0%   100.0%    0.76s   0.000232      200
# openrouter/openai/gpt-oss-20b:free                    60.0%    80.0%    6.36s   0.000000      400
# openrouter/google/gemma-4-26b-a4b-it:free             60.0%   100.0%    7.05s   0.000000      200
