"""Smoke-check watsonx via the official SDK (IAM + one chat call).

    uv run python -m lab05_watsonx_rag.check

Root ``.env``:
    WATSONX_API_KEY, WATSONX_PROJECT_ID, WATSONX_URL, WATSONX_MODEL_ID
    WATSONX_MAX_NEW_TOKENS, WATSONX_TEMPERATURE
"""

from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from shared.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} in root .env")
    return value


def main() -> None:
    load_dotenv()
    try:
        api_key = _require("WATSONX_API_KEY")
        project_id = _require("WATSONX_PROJECT_ID")
        url = _require("WATSONX_URL")
        model_id = _require("WATSONX_MODEL_ID")
        max_new_tokens = int(_require("WATSONX_MAX_NEW_TOKENS"))
        temperature = float(_require("WATSONX_TEMPERATURE"))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc

    logger.info("Creating APIClient for smoke-check")
    client = APIClient(Credentials(url=url, api_key=api_key))
    client.set.default_project(project_id)

    logger.info("Smoke chat model=%s", model_id)
    model = ModelInference(model_id=model_id, api_client=client)
    response = model.chat(
        messages=[
            {"role": "system", "content": "Reply with exactly one word."},
            {"role": "user", "content": "Say pong"},
        ],
        params={
            "max_completion_tokens": max_new_tokens,
            "temperature": temperature,
        },
    )
    # Chat API: first choice holds the model reply (we only request one).
    text = str(response["choices"][0]["message"]["content"]).strip()
    print(f"OK chat model={model_id}: {text!r}")


if __name__ == "__main__":
    main()
