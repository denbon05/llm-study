"""
Homework helper: compare Gemini models as an intent-detector.

What this script does:
1. Loads the same 10 help-desk tickets + intent taxonomy from fixtures/
2. Asks several Gemini models to classify each ticket
3. Scores accuracy, latency, and stability in code
4. Prints a small summary to pick a model for the help-desk agent

Price is NOT computed here (free tier has no reliable per-call bill).
Use printed token counts + Google's public pricing page to compare cost manually.

Run:
    uv run python -m lab02_intent_model_bakeoff.compare_intent_models
"""

from __future__ import annotations

import csv
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ---------------------------------------------------------------------------
# Settings to tweak
# ---------------------------------------------------------------------------

# At least 3 models from AI Studio / Gemini API gallery.
# Older IDs (gemini-2.0-*, gemini-2.5-*) often fail
# Edit this list if a name is unavailable on the API free key.
MODELS = [
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
]

# How many times to classify the SAME ticket (for stability).
# 2 is enough for a first homework pass; raise later if you want.
STABILITY_RUNS = 2

# Pause between API calls so free-tier rate limits are less likely to trip.
SLEEP_BETWEEN_CALLS_SEC = 1.5

# How many times to retry a temporary 429 before giving up on that call.
MAX_RETRIES_ON_429 = 3

# Low temperature => more deterministic labels (good for a classifier).
TEMPERATURE = 0.0

# Paths to the fixture files next to this script.
FIXTURES_DIR = Path(__file__).parent / "fixtures"
CONTEXT_PATH = FIXTURES_DIR / "basic_context.md"
TICKETS_PATH = FIXTURES_DIR / "basic_tickets.csv"

# Allowed labels (must match fixtures / homework taxonomy).
VALID_INTENTS = {
    "billing",
    "technical_issue",
    "account_access",
    "feature_request",
    "how_to",
    "cancellation",
    "complaint",
}


# ---------------------------------------------------------------------------
# Small data containers
# ---------------------------------------------------------------------------


@dataclass
class Ticket:
    number: int
    text: str
    expected: str


@dataclass
class CallResult:
    """One API call for one ticket."""

    predicted: str
    latency_sec: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw_text: str = ""
    error: str | None = None
    # True when this model has no free-tier quota (limit: 0) — skip the rest.
    hard_quota: bool = False


@dataclass
class ModelScore:
    """Aggregated metrics for one model across the whole ticket pack."""

    model: str
    total_tickets: int = 0
    correct: int = 0
    latencies: list[float] = field(default_factory=list)
    # ticket number -> list of predicted labels across stability runs
    predictions_by_ticket: dict[int, list[str]] = field(default_factory=dict)
    input_tokens_total: int = 0
    output_tokens_total: int = 0
    errors: int = 0

    @property
    def accuracy(self) -> float:
        if self.total_tickets == 0:
            return 0.0
        return self.correct / self.total_tickets

    @property
    def avg_latency_sec(self) -> float:
        if not self.latencies:
            return 0.0
        return sum(self.latencies) / len(self.latencies)

    @property
    def stability(self) -> float:
        """Share of tickets where all stability runs returned the same label."""
        if not self.predictions_by_ticket:
            return 0.0
        stable = 0
        for labels in self.predictions_by_ticket.values():
            # Ignore empty / error markers when checking agreement.
            clean = [label for label in labels if label]
            if clean and len(set(clean)) == 1:
                stable += 1
        return stable / len(self.predictions_by_ticket)


# ---------------------------------------------------------------------------
# Loading fixtures
# ---------------------------------------------------------------------------


def load_context(path: Path) -> str:
    """Read the product + intent taxonomy text used in the prompt."""
    return path.read_text(encoding="utf-8")


def load_tickets(path: Path) -> list[Ticket]:
    """Read the labeled ticket pack from CSV."""
    tickets: list[Ticket] = []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            tickets.append(
                Ticket(
                    number=int(row["#"]),
                    text=row["Ticket text"].strip(),
                    expected=row["Expected intent"].strip(),
                )
            )
    return tickets


# ---------------------------------------------------------------------------
# Prompt + response parsing
# ---------------------------------------------------------------------------


def build_prompt(context: str, ticket_text: str) -> str:
    """
    Same prompt for every model/ticket so the comparison is fair.

    We ask for ONE label only — easier to score automatically.
    """
    return f"""You are an intent-detector for a help desk agent.

Use ONLY this context and taxonomy:
{context}

Task: classify the customer ticket below into exactly ONE intent.
Reply with ONLY the intent label (snake_case), nothing else.
Valid labels: {", ".join(sorted(VALID_INTENTS))}

Customer ticket:
{ticket_text}
"""


def parse_intent(raw_text: str) -> str:
    """
    Turn messy model output into a single intent label if possible.

    Models sometimes add quotes, punctuation, or a short sentence.
    We look for a known label inside the reply.
    """
    if not raw_text:
        return ""

    cleaned = raw_text.strip().strip("`\"'").lower()

    # Best case: the whole reply is already a valid label.
    if cleaned in VALID_INTENTS:
        return cleaned

    # Otherwise: find the first known label as a whole word.
    for intent in VALID_INTENTS:
        if re.search(rf"\b{re.escape(intent)}\b", cleaned):
            return intent

    return cleaned  # keep raw-ish text so the summary can show mismatches


# ---------------------------------------------------------------------------
# Calling Gemini
# ---------------------------------------------------------------------------


def short_error(exc: BaseException) -> str:
    """Keep terminal output readable (API errors are huge otherwise)."""
    text = str(exc)
    # Pull the human message if Google wrapped it in a big dict-like string.
    match = re.search(r"'message': '([^']+)'", text)
    if match:
        return match.group(1)[:200]
    return text[:200]


def is_hard_quota_exhausted(exc: BaseException) -> bool:
    """
    True when this model cannot be used on the current free key
    (shut down / no quota / blocked for new users) — not a short pause.
    """
    text = str(exc)
    return (
        "limit: 0" in text
        or "limit:0" in text
        or "no longer available to new users" in text
    )


def retry_delay_sec(exc: BaseException) -> float | None:
    """Read Google's suggested wait time from a 429, if present."""
    text = str(exc)
    match = re.search(r"Please retry in ([0-9.]+)s", text)
    if match:
        return float(match.group(1))
    return None


def classify_ticket(
    client: genai.Client,
    model: str,
    context: str,
    ticket_text: str,
) -> CallResult:
    """Send one ticket to one model and capture label + latency + tokens."""
    prompt = build_prompt(context, ticket_text)
    started = time.perf_counter()

    for attempt in range(1, MAX_RETRIES_ON_429 + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=TEMPERATURE,
                ),
            )
            latency = time.perf_counter() - started
            raw = (response.text or "").strip()

            # Token usage helps you estimate price manually later.
            input_tokens = None
            output_tokens = None
            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                input_tokens = getattr(usage, "prompt_token_count", None)
                output_tokens = getattr(usage, "candidates_token_count", None)

            return CallResult(
                predicted=parse_intent(raw),
                latency_sec=latency,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                raw_text=raw,
            )
        except Exception as exc:  # noqa: BLE001 - homework: surface any API error
            # No free quota for this model at all → stop retrying.
            if is_hard_quota_exhausted(exc):
                latency = time.perf_counter() - started
                return CallResult(
                    predicted="",
                    latency_sec=latency,
                    error=short_error(exc),
                    hard_quota=True,
                )

            # Temporary rate limit → wait and retry a few times.
            delay = retry_delay_sec(exc)
            if delay is not None and attempt < MAX_RETRIES_ON_429:
                print(f"    rate-limited, waiting {delay:.0f}s then retry...")
                time.sleep(delay + 0.5)
                continue

            latency = time.perf_counter() - started
            return CallResult(
                predicted="",
                latency_sec=latency,
                error=short_error(exc),
            )

    # Unreachable, but keeps type-checkers happy.
    return CallResult(predicted="", latency_sec=0.0, error="unknown error")


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------


def evaluate_model(
    client: genai.Client,
    model: str,
    context: str,
    tickets: list[Ticket],
) -> ModelScore:
    """Run the full ticket pack for one model (with stability repeats)."""
    score = ModelScore(model=model, total_tickets=len(tickets))

    print(f"\n=== Model: {model} ===")

    for ticket in tickets:
        score.predictions_by_ticket[ticket.number] = []
        run_labels: list[str] = []

        for run_idx in range(1, STABILITY_RUNS + 1):
            result = classify_ticket(client, model, context, ticket.text)
            score.latencies.append(result.latency_sec)

            if result.input_tokens:
                score.input_tokens_total += result.input_tokens
            if result.output_tokens:
                score.output_tokens_total += result.output_tokens

            if result.error:
                score.errors += 1
                label = ""
                print(
                    f"  ticket {ticket.number} run {run_idx}: "
                    f"ERROR ({result.error})"
                )
                # Model unavailable on free tier → don't burn the whole run.
                if result.hard_quota:
                    print(
                        f"  Skipping remaining tickets for {model}: "
                        "no usable free-tier quota (often a shut-down model)."
                    )
                    return score
            else:
                label = result.predicted
                mark = "OK" if label == ticket.expected else "WRONG"
                print(
                    f"  ticket {ticket.number} run {run_idx}: "
                    f"pred={label!r} expected={ticket.expected!r} "
                    f"[{mark}] {result.latency_sec:.2f}s"
                )

            run_labels.append(label)
            score.predictions_by_ticket[ticket.number].append(label)

            # Be kind to free-tier quotas.
            time.sleep(SLEEP_BETWEEN_CALLS_SEC)

        # Accuracy uses the first successful run (or first run if all failed).
        first_label = next((label for label in run_labels if label), "")
        if first_label == ticket.expected:
            score.correct += 1

    return score


def print_summary(scores: list[ModelScore]) -> None:
    """Print a compact comparison table + a simple recommendation."""
    print("\n" + "=" * 72)
    print("SUMMARY (price: compare manually via token totals + Google pricing)")
    print("=" * 72)
    header = (
        f"{'model':<28} {'acc':>6} {'avg_s':>7} "
        f"{'stable':>7} {'in_tok':>8} {'out_tok':>8} {'err':>4}"
    )
    print(header)
    print("-" * len(header))

    for score in scores:
        print(
            f"{score.model:<28} "
            f"{score.accuracy:>5.0%} "
            f"{score.avg_latency_sec:>7.2f} "
            f"{score.stability:>6.0%} "
            f"{score.input_tokens_total:>8} "
            f"{score.output_tokens_total:>8} "
            f"{score.errors:>4}"
        )

    # Naive homework helper: best accuracy, then faster, then more stable.
    ranked = sorted(
        scores,
        key=lambda s: (s.accuracy, -s.avg_latency_sec, s.stability),
        reverse=True,
    )
    best = ranked[0]
    print(
        f"\nSuggested intent-detector (by accuracy, then speed, then stability): "
        f"{best.model}"
    )
    print(
        "Remember to factor price in manually before locking the choice "
        "for the help-desk agent."
    )


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit(
            "Missing GEMINI_API_KEY. Add it to .env (see labs/lab02_intent_model_bakeoff/README.md)."
        )

    # Simulate help desk system with simple samples
    context = load_context(CONTEXT_PATH)
    tickets = load_tickets(TICKETS_PATH)
    print(
        f"Loaded {len(tickets)} tickets and context from {FIXTURES_DIR}.\n"
        f"Comparing {len(MODELS)} models, {STABILITY_RUNS} runs each."
    )

    client = genai.Client(api_key=api_key)
    scores = [
        evaluate_model(client, model, context, tickets) for model in MODELS
    ]
    print_summary(scores)


if __name__ == "__main__":
    main()

"""
========================================================================
SUMMARY (price: compare manually via token totals + Google pricing)
========================================================================
model                           acc   avg_s  stable   in_tok  out_tok  err
--------------------------------------------------------------------------
gemini-3.5-flash              100%    9.93    90%     5106       46    0
gemini-3.1-flash-lite          90%    4.13   100%     5106       48    0
gemini-flash-lite-latest       90%    0.46   100%     5106       48    0

Suggested intent-detector (by accuracy, then speed, then stability): gemini-3.5-flash
Remember to factor price in manually before locking the choice for the help-desk agent.
"""
