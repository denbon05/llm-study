"""Cross-encoder reranking of text passages via watsonx."""

from __future__ import annotations

import logging

from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai.foundation_models import Rerank
from ibm_watsonx_ai.foundation_models.schema import (
    RerankParameters,
    RerankReturnOptions,
)

from lab05_watsonx_rag.types import Passage

logger = logging.getLogger(__name__)


def rerank(
    api_client: APIClient,
    model_id: str,
    query: str,
    passages: list[Passage],
    *,
    top_n: int,
    truncate_input_tokens: int,
) -> list[Passage]:
    """Return up to ``top_n`` passages ordered by relevance to ``query``."""
    query = query.strip()
    if not query:
        raise ValueError("query must be non-empty")
    if top_n < 1:
        raise ValueError("top_n must be >= 1")
    if truncate_input_tokens < 1:
        raise ValueError("truncate_input_tokens must be >= 1")
    if not passages:
        logger.info("No passages to rerank")
        return []

    logger.info(
        "Reranking %d passage(s) with %s top_n=%d truncate=%d",
        len(passages),
        model_id,
        top_n,
        truncate_input_tokens,
    )
    ranker = Rerank(model_id=model_id, api_client=api_client)
    params = RerankParameters(
        truncate_input_tokens=truncate_input_tokens,
        return_options=RerankReturnOptions(top_n=top_n, inputs=True),
    )
    raw = ranker.generate(
        query=query,
        inputs=[passage.text for passage in passages],
        params=params,
    )

    results = raw.get("results") or []
    ordered: list[Passage] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        # index points into the inputs list we sent to rerank.
        if not isinstance(index, int) or not (0 <= index < len(passages)):
            continue
        base = passages[index]
        score = item.get("score")
        try:
            score_f = float(score) if score is not None else base.score
        except (TypeError, ValueError):
            score_f = base.score
        ordered.append(
            Passage(
                text=base.text,
                score=score_f,
                source=base.source,
                metadata=base.metadata,
            )
        )

    logger.info("Rerank kept %d passage(s)", len(ordered))
    return ordered[:top_n]
