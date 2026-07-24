"""Shared constants for the lab03_rag_pipeline lab."""

from __future__ import annotations

import os
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parents[1]
CACHE_PATH = LAB_DIR / ".embeddings_cache.jsonl"

# Gemini embedding (index + query must match)
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMS = 768  # Vertex AI Search custom-embedding max
EMBED_FIELD = "embedding_vector"

LOCATION = "global"
CHAT_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-flash-lite-latest")
