"""Pipeline knobs and on-disk paths (not secrets)."""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = PACKAGE_DIR / "corpus"
CHUNKS_PATH = PACKAGE_DIR / "data" / "chunks.json"
EMBEDDINGS_PATH = PACKAGE_DIR / "data" / "embeddings.npy"

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# Doc and query must share one embedding space (same model).
EMBEDDING_MODEL_ID = "intfloat/multilingual-e5-large"

# E5 expects these; set both to "" for Granite and most other models.
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

TOP_K = 5
# Cosine score cutoff — retune when you change embedding model (score
# scales differ across models / corpus size).
MIN_SCORE = 0.8
