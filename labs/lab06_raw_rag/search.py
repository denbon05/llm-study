"""Brute-force cosine similarity search over the local store."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

import numpy as np
from ibm_watsonx_ai import APIClient

from lab06_raw_rag import config, constants
from lab06_raw_rag.client import make_api_client
from lab06_raw_rag.embed import embed_query
from lab06_raw_rag.store import load_store
from shared.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def _cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Cosine similarity in [-1, 1]; higher is more similar."""
    # Dot product: how much the two vectors point the same way (unnormalized).
    dot = float(np.dot(left, right))
    # L2 norm: vector length (magnitude). Cosine divides by both lengths.
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    # Zero-length vector → direction is undefined; treat as "not similar".
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _citation_source(chunk: dict[str, Any]) -> str:
    source = str(chunk.get("source", "?"))
    chunk_idx = chunk.get("chunk_idx")
    if chunk_idx is None:
        return source
    return f"{source}#{chunk_idx}"


def search(
    query: str,
    api_client: APIClient,
    *,
    top_k: int = constants.TOP_K,
    min_score: float = constants.MIN_SCORE,
) -> list[dict[str, Any]]:
    """Return top citations for *query* after cosine ranking and filtering.

    This lab uses brute-force search: score the query against *every* stored
    vector, then sort. Fine for tiny corpora. Production systems add an ANN
    index (FAISS, HNSW, ScaNN, pgvector, …) so they only visit a small
    candidate set instead of all N vectors.
    """
    chunks, embeddings = load_store()
    query_vec = np.asarray(embed_query(api_client, query), dtype=np.float32)

    # embeddings.shape[0] == number of stored chunks (one vector per chunk).
    chunk_count = embeddings.shape[0]
    scored: list[tuple[float, int]] = []
    for row_idx in range(chunk_count):
        score = _cosine_similarity(embeddings[row_idx], query_vec)
        scored.append((score, row_idx))

    # Highest cosine similarity first (item[0] is the score).
    ranked = sorted(scored, key=lambda item: item[0], reverse=True)

    citations: list[dict[str, Any]] = []
    for score, row_idx in ranked:
        if score < min_score:
            logger.warning(
                "Dropping remaining candidates: next best score=%.4f "
                "is below min_score=%.2f (chunk %s)",
                score,
                min_score,
                _citation_source(chunks[row_idx]),
            )
            break
        if len(citations) >= top_k:
            logger.warning(
                "Reached top_k=%d; ignoring remaining lower-scoring chunks",
                top_k,
            )
            break
        chunk = chunks[row_idx]
        citations.append(
            {
                "text": str(chunk.get("text", "")),
                "source": _citation_source(chunk),
                "score": score,
            }
        )

    logger.info(
        "Search returned %d citation(s) (top_k=%d, min_score=%.2f)",
        len(citations),
        top_k,
        min_score,
    )
    return citations


def print_citations(citations: list[dict[str, Any]]) -> None:
    """Print search hits to stdout for the CLI."""
    if not citations:
        print("(no results above threshold)")
        return
    for rank, citation in enumerate(citations, start=1):
        score = citation["score"]
        first_line = (citation["text"].splitlines() or [""])[0]
        print(f"[{rank}] {citation['source']} score={score:.4f}")
        print(f"    {first_line}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search the local RAG store")
    parser.add_argument("question", help="search query")
    args = parser.parse_args(argv)

    try:
        settings = config.load_settings()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    try:
        client = make_api_client(settings)
        citations = search(args.question, client)
    except Exception as exc:
        logger.exception("Search failed")
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print_citations(citations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
