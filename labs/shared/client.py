"""LiteLLM Shared Client — one seam for all lab LLM calls.

Why this exists:
- Labs should not dig into provider-specific response shapes.
- Homework bakeoffs need latency / tokens / cost on every call.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, TypeVar

from litellm import completion, completion_cost
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass
class GenerateResult:
    """Parsed model output + telemetry for one LLM call.

    `output` is either a Pydantic instance (when `schema=` was passed)
    or the raw text string (plain completion).
    """

    output: Any
    latency: float  # seconds (wall clock)
    token_usage: dict[str, int | None]  # input / output / total
    cost: float  # USD estimate from LiteLLM (may be 0.0 on free tiers)


def generate(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    schema: type[T] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 200,
) -> GenerateResult:
    """Call an LLM through LiteLLM and return output + telemetry.

    Structured output tip:
    Pass a Pydantic model as `schema=`. LiteLLM asks the provider for JSON
    that matches that schema; we then validate it with Pydantic.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if schema is not None:
        # LiteLLM accepts a Pydantic class as response_format for many providers.
        kwargs["response_format"] = schema

    logger.info(
        "\nLLM call model=%s schema=%s max_tokens=%s",
        model,
        None if schema is None else schema.__name__,
        max_tokens,
    )

    started = time.perf_counter()
    response = completion(**kwargs)
    latency = time.perf_counter() - started

    content = response.choices[0].message.content or ""
    if schema is not None:
        # Split parse vs schema: json.loads → JSONDecodeError (truncation /
        # garbage); model_validate → ValidationError (wrong types / enums).
        output: Any = schema.model_validate(json.loads(content))
    else:
        output = content

    usage = getattr(response, "usage", None)
    token_usage = {
        "input": getattr(usage, "prompt_tokens", None) if usage else None,
        "output": getattr(usage, "completion_tokens", None) if usage else None,
        "total": getattr(usage, "total_tokens", None) if usage else None,
    }

    try:
        cost = float(completion_cost(completion_response=response) or 0.0)
    except Exception as exc:
        # Some free / obscure models have no price row in LiteLLM yet.
        logger.warning(
            "completion_cost failed for model=%s (%s); using cost=0.0",
            model,
            exc,
        )
        cost = 0.0

    logger.info(
        "LLM done latency=%.2fs tokens=%s cost=$%.6f",
        latency,
        token_usage,
        cost,
    )
    return GenerateResult(
        output=output,
        latency=latency,
        token_usage=token_usage,
        cost=cost,
    )
