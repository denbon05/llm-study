"""CLI: corpus/*.md → chunk → embed → local store on disk."""

from __future__ import annotations

import logging
import sys

import numpy as np

from lab06_raw_rag import config, constants
from lab06_raw_rag.chunker import chunk_corpus
from lab06_raw_rag.client import make_api_client
from lab06_raw_rag.embed import embed_passages
from lab06_raw_rag.store import save_store
from shared.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def ingest() -> None:
    """Build ``data/chunks.json`` and ``data/embeddings.npy`` from corpus."""
    logger.info("Ingest paths: corpus=%s", constants.CORPUS_DIR)
    logger.info(
        "Output paths: chunks=%s embeddings=%s",
        constants.CHUNKS_PATH,
        constants.EMBEDDINGS_PATH,
    )

    settings = config.load_settings()
    client = make_api_client(settings)

    chunks = chunk_corpus(constants.CORPUS_DIR)
    if not chunks:
        raise RuntimeError(f"No chunks produced from {constants.CORPUS_DIR}")

    texts = [str(chunk["text"]) for chunk in chunks]
    vectors = embed_passages(client, texts)
    embeddings = np.asarray(vectors, dtype=np.float32)

    save_store(chunks, embeddings)
    logger.info(
        "Ingest complete: %d chunks, embeddings shape=%s",
        len(chunks),
        embeddings.shape,
    )


def main() -> int:
    try:
        ingest()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Ingest failed")
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
