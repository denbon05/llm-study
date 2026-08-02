"""Watsonx auth settings loaded from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} in root .env")
    return value


@dataclass(frozen=True)
class Settings:
    """Watsonx auth settings for embeddings."""

    api_key: str
    project_id: str
    url: str


def load_settings() -> Settings:
    """Read required watsonx auth vars from the process environment."""
    load_dotenv()
    return Settings(
        api_key=_require("WATSONX_API_KEY"),
        project_id=_require("WATSONX_PROJECT_ID"),
        url=_require("WATSONX_URL"),
    )
