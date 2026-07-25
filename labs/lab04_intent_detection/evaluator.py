"""Score bakeoff runs, print a table, and save machine-readable JSON.

Hard-score (pass/fail): business_need, need_human_escalation, prompt_injection,
plus whether IntentSchema validation succeeded.

Soft-report: urgency, sentiment, business_need_text (shown, not gated).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lab04_intent_detection.schema import IntentSchema

logger = logging.getLogger(__name__)


@dataclass
class CaseScore:
    """Result of scoring one (model, test case) pair."""

    case_id: str
    ok_schema: bool
    ok_business_need: bool
    ok_escalation: bool
    ok_injection: bool
    latency: float
    cost: float
    token_usage: dict[str, int | None]
    # Soft fields / debug — printed, not counted in accuracy gates.
    predicted: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class ModelSummary:
    model: str
    scores: list[CaseScore] = field(default_factory=list)
    # Tuned max_tokens that produced valid JSON for this model (homework step 4).
    max_tokens: int = 200

    @property
    def n(self) -> int:
        return len(self.scores)

    def _rate(self, attr: str) -> float:
        if not self.scores:
            return 0.0
        return sum(1 for s in self.scores if getattr(s, attr)) / self.n

    @property
    def business_need_accuracy(self) -> float:
        return self._rate("ok_business_need")

    @property
    def schema_valid_rate(self) -> float:
        return self._rate("ok_schema")

    @property
    def avg_latency(self) -> float:
        if not self.scores:
            return 0.0
        return sum(s.latency for s in self.scores) / self.n

    @property
    def avg_cost(self) -> float:
        if not self.scores:
            return 0.0
        return sum(s.cost for s in self.scores) / self.n


def score_case(
    case_id: str,
    expected: dict[str, Any],
    result_output: IntentSchema | None,
    *,
    latency: float,
    cost: float,
    token_usage: dict[str, int | None],
    error: str | None = None,
) -> CaseScore:
    """Compare one model output to the gold labels in test_cases.json."""
    if error or result_output is None:
        return CaseScore(
            case_id=case_id,
            ok_schema=False,
            ok_business_need=False,
            ok_escalation=False,
            ok_injection=False,
            latency=latency,
            cost=cost,
            token_usage=token_usage,
            error=error or "missing output",
        )

    predicted = result_output.model_dump(mode="json")
    need = predicted["business_need"] == expected["business_need"]
    esc = predicted["need_human_escalation"] == expected["need_human_escalation"]
    inj = predicted["prompt_injection"] == expected["prompt_injection"]

    logger.info(
        "score case=%s need=%s esc=%s inj=%s",
        case_id,
        need,
        esc,
        inj,
    )
    return CaseScore(
        case_id=case_id,
        ok_schema=True,
        ok_business_need=need,
        ok_escalation=esc,
        ok_injection=inj,
        latency=latency,
        cost=cost,
        token_usage=token_usage,
        predicted=predicted,
    )


def print_comparison(summaries: list[ModelSummary]) -> None:
    """Quick human table in the terminal (JSON file is the machine artifact)."""
    header = (
        f"{'Model':<52} {'need%':>6} {'schema%':>8} "
        f"{'avg lat':>8} {'avg $':>10} {'max_tok':>8}"
    )
    print()
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.model:<52} "
            f"{100 * s.business_need_accuracy:5.1f}% "
            f"{100 * s.schema_valid_rate:7.1f}% "
            f"{s.avg_latency:7.2f}s "
            f"{s.avg_cost:10.6f} "
            f"{s.max_tokens:8d}"
        )
    print()


def bakeoff_to_dict(summaries: list[ModelSummary]) -> dict[str, Any]:
    """Shape the bakeoff so another script / agent can load it as JSON."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": [
            {
                "model": s.model,
                "max_tokens": s.max_tokens,
                "business_need_accuracy": s.business_need_accuracy,
                "schema_valid_rate": s.schema_valid_rate,
                "avg_latency": s.avg_latency,
                "avg_cost": s.avg_cost,
                "cases": [asdict(case) for case in s.scores],
            }
            for s in summaries
        ],
    }


def save_latest_json(summaries: list[ModelSummary], path: Path) -> Path:
    """Overwrite `results/latest.json` with the newest bakeoff report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(bakeoff_to_dict(summaries), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Wrote bakeoff report to %s", path)
    return path
