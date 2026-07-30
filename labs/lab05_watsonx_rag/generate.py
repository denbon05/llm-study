"""Grounded text generation from passages."""

from __future__ import annotations

import logging

from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai.foundation_models import ModelInference

from lab05_watsonx_rag.types import Passage

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You answer using only the provided context passages. "
    "If the context is insufficient, say so. "
    "Reply in the same language as the question. "
    "Be concise and cite sources by filename when available."
)


def _format_context(passages: list[Passage]) -> str:
    """Render passages as a numbered context block."""
    blocks: list[str] = []
    for i, passage in enumerate(passages, start=1):  # 1-based labels in context
        label = passage.source or f"passage-{i}"
        blocks.append(f"[{i}] source={label}\n{passage.text}")
    return "\n\n".join(blocks)


def build_messages(
    question: str, passages: list[Passage]
) -> list[dict[str, str]]:
    """Build chat messages from question + passages."""
    context = _format_context(passages) if passages else "(no context)"
    return [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question.strip()}",
        },
    ]


def generate(
    api_client: APIClient,
    model_id: str,
    question: str,
    passages: list[Passage],
    *,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """Generate an answer string grounded on ``passages``."""
    question = question.strip()
    if not question:
        raise ValueError("question must be non-empty")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")

    logger.info(
        "Generating with %s passages=%d max_new_tokens=%d",
        model_id,
        len(passages),
        max_new_tokens,
    )
    model = ModelInference(model_id=model_id, api_client=api_client)
    response = model.chat(
        messages=build_messages(question, passages),
        params={
            "max_completion_tokens": max_new_tokens,
            "temperature": temperature,
        },
    )
    # Chat API: first choice holds the model reply (we only request one).
    answer = str(response["choices"][0]["message"]["content"]).strip()
    logger.info("Generation done (%d chars)", len(answer))
    return answer
