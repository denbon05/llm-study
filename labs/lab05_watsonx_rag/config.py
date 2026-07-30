"""Load lab settings from the environment (no magic numbers in call sites)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} in root .env")
    return value


def _require_int(name: str) -> int:
    return int(_require(name))


def _require_float(name: str) -> float:
    return float(_require(name))


@dataclass(frozen=True)
class Settings:
    """Runtime knobs for the watsonx RAG CLI."""

    api_key: str
    project_id: str
    url: str
    vector_index_id: str
    chat_model_id: str
    rerank_model_id: str
    retrieve_top_k: int
    rerank_top_n: int
    rerank_truncate_input_tokens: int
    max_new_tokens: int
    temperature: float


def load_settings() -> Settings:
    """Read required watsonx settings from the process environment."""
    load_dotenv()
    return Settings(
        api_key=_require("WATSONX_API_KEY"),
        project_id=_require("WATSONX_PROJECT_ID"),
        url=_require("WATSONX_URL"),
        vector_index_id=_require("WATSONX_VECTOR_INDEX_ID"),
        chat_model_id=_require("WATSONX_MODEL_ID"),
        rerank_model_id=_require("WATSONX_RERANK_MODEL_ID"),
        retrieve_top_k=_require_int("WATSONX_RETRIEVE_TOP_K"),
        rerank_top_n=_require_int("WATSONX_RERANK_TOP_N"),
        rerank_truncate_input_tokens=_require_int(
            "WATSONX_RERANK_TRUNCATE_INPUT_TOKENS"
        ),
        max_new_tokens=_require_int("WATSONX_MAX_NEW_TOKENS"),
        temperature=_require_float("WATSONX_TEMPERATURE"),
    )
