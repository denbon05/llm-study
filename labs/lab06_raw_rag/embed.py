"""Embed texts via watsonx Embeddings API."""

from __future__ import annotations

import logging

from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai.foundation_models import Embeddings

from lab06_raw_rag import constants

logger = logging.getLogger(__name__)

# Watsonx batch size; keeps progress logs meaningful on larger corpora.
_EMBED_BATCH_SIZE = 32


def _make_embedder(api_client: APIClient) -> Embeddings:
    return Embeddings(
        model_id=constants.EMBEDDING_MODEL_ID,
        api_client=api_client,
    )


def embed_passages(api_client: APIClient, texts: list[str]) -> list[list[float]]:
    """Embed document passages (optional passage prefix)."""
    if not texts:
        return []

    prefixed = [f"{constants.PASSAGE_PREFIX}{text}" for text in texts]
    embedder = _make_embedder(api_client)
    vectors: list[list[float]] = []
    total = len(prefixed)

    for start in range(0, total, _EMBED_BATCH_SIZE):
        batch = prefixed[start : start + _EMBED_BATCH_SIZE]
        end = min(start + len(batch), total)
        logger.info(
            "Embedding passages %d-%d of %d with %s",
            start + 1,
            end,
            total,
            constants.EMBEDDING_MODEL_ID,
        )
        try:
            vectors.extend(embedder.embed_documents(batch))
        except Exception:
            logger.exception(
                "Passage embedding failed for batch %d-%d", start + 1, end
            )
            raise

    logger.info("Embedded %d passage(s)", len(vectors))
    return vectors


def embed_query(api_client: APIClient, query: str) -> list[float]:
    """Embed a search query (optional query prefix)."""
    prefixed = f"{constants.QUERY_PREFIX}{query}"
    embedder = _make_embedder(api_client)
    logger.info("Embedding query with %s", constants.EMBEDDING_MODEL_ID)
    try:
        return embedder.embed_query(prefixed)
    except Exception:
        logger.exception("Query embedding failed")
        raise
