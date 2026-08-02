"""Fixed-size character chunking with overlap."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from lab06_raw_rag import constants

logger = logging.getLogger(__name__)


def chunk_text(text: str, source: str) -> list[dict[str, Any]]:
    """Split *text* into overlapping character chunks from *source*."""
    if not text:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    chunk_idx = 0
    while start < len(text):
        end = start + constants.CHUNK_SIZE
        chunks.append(
            {
                "text": text[start:end],
                "source": source,
                "chunk_idx": chunk_idx,
            }
        )
        chunk_idx += 1
        if end >= len(text):
            break
        start = end - constants.CHUNK_OVERLAP
    return chunks


def chunk_file(path: Path) -> list[dict[str, Any]]:
    """Read one markdown file and return chunk records."""
    text = path.read_text(encoding="utf-8")
    source = path.name
    file_chunks = chunk_text(text, source)
    logger.info("Chunked %s into %d chunk(s)", source, len(file_chunks))
    return file_chunks


def chunk_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Chunk every ``*.md`` file under *corpus_dir* in sorted order."""
    # Sort so ingest order is stable across runs / OSes (glob order is not
    # guaranteed). Stable order keeps JSON rows aligned with .npy rows.
    sorted_paths = sorted(corpus_dir.glob("*.md"))
    if not sorted_paths:
        logger.warning("No .md files found in %s", corpus_dir)

    all_chunks: list[dict[str, Any]] = []
    for path in sorted_paths:
        all_chunks.extend(chunk_file(path))
    logger.info(
        "Corpus chunking complete: %d file(s), %d chunk(s)",
        len(sorted_paths),
        len(all_chunks),
    )
    return all_chunks
