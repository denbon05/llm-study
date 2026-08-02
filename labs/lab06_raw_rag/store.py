"""Persist and load the local chunk + embeddings store on disk."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from lab06_raw_rag import constants

logger = logging.getLogger(__name__)


def _check_alignment(chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
    # Two different meanings of "dimension" — don't mix them up:
    #
    # 1) Array layout (NumPy ndim / shape): how we *organize* the numbers.
    #    - 1-D array shape (1024,) = one vector
    #    - 2-D array shape (7, 1024) = a table: 7 vectors stacked as rows
    #    We require 2-D so row i is chunk i's vector.
    #
    # 2) Embedding size (shape[1], here 1024): how long *each* vector is.
    #    That high number is the model’s feature space — unrelated to "2-D".
    if embeddings.ndim != 2:
        raise ValueError(
            "embeddings must be a 2-D matrix "
            f"(rows=chunks, cols=embedding size), got shape {embeddings.shape}"
        )
    if embeddings.shape[0] != len(chunks):
        raise ValueError(
            "chunks/embeddings row mismatch: "
            f"{len(chunks)} chunks vs {embeddings.shape[0]} rows"
        )


def save_store(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    *,
    chunks_path: Path = constants.CHUNKS_PATH,
    embeddings_path: Path = constants.EMBEDDINGS_PATH,
) -> None:
    """Write chunk metadata and aligned embedding matrix to disk."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    _check_alignment(chunks, matrix)

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)

    chunks_path.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    np.save(embeddings_path, matrix)

    logger.info(
        "Saved store: %d chunks, embeddings shape=%s → %s, %s",
        len(chunks),
        matrix.shape,
        chunks_path,
        embeddings_path,
    )


def load_store(
    *,
    chunks_path: Path = constants.CHUNKS_PATH,
    embeddings_path: Path = constants.EMBEDDINGS_PATH,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load chunk metadata and embedding matrix; verify row alignment."""
    if not chunks_path.is_file():
        raise FileNotFoundError(f"Missing chunks file: {chunks_path}")
    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Missing embeddings file: {embeddings_path}")

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list):
        raise ValueError(f"Expected a JSON list in {chunks_path}")

    embeddings = np.load(embeddings_path)
    _check_alignment(chunks, embeddings)

    # shape[0] is chunk count; shape[1] is embedding length (e.g. 1024).
    logger.info(
        "Loaded store: %d chunks, embeddings shape=%s "
        "(rows=chunk count, cols=embedding size)",
        len(chunks),
        embeddings.shape,
    )
    return chunks, embeddings
