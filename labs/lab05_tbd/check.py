"""Smoke-check watsonx prod: IAM token + one text generation call.

    uv run python -m lab05_tbd.check

Root `.env`:
    WATSONX_API_KEY=...
    WATSONX_PROJECT_ID=...
    WATSONX_URL=https://us-south.ml.cloud.ibm.com   # optional
    WATSONX_MODEL_ID=ibm/granite-3-8b-instruct      # optional
"""

from __future__ import annotations

import os
import sys

import requests
from dotenv import load_dotenv

IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"
DEFAULT_URL = "https://us-south.ml.cloud.ibm.com"
DEFAULT_MODEL = "ibm/granite-3-8b-instruct"
API_VERSION = "2024-05-31"


def main() -> None:
    load_dotenv()
    api_key = os.getenv("WATSONX_API_KEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")
    if not api_key or not project_id:
        print(
            "Set WATSONX_API_KEY and WATSONX_PROJECT_ID in root .env",
            file=sys.stderr,
        )
        raise SystemExit(1)

    base_url = os.getenv("WATSONX_URL", DEFAULT_URL).rstrip("/")
    model_id = os.getenv("WATSONX_MODEL_ID", DEFAULT_MODEL)

    token_resp = requests.post(
        IAM_TOKEN_URL,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": api_key,
        },
        timeout=30,
    )
    if token_resp.status_code != 200:
        raise SystemExit(f"IAM failed ({token_resp.status_code}): {token_resp.text[:500]}")
    token = token_resp.json()["access_token"]
    print("OK IAM token")

    gen_resp = requests.post(
        f"{base_url}/ml/v1/text/generation",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
        params={"version": API_VERSION},
        json={
            "model_id": model_id,
            "project_id": project_id,
            "input": "Reply with exactly one word: pong",
            "parameters": {"max_new_tokens": 16, "temperature": 0},
        },
        timeout=90,
    )
    if gen_resp.status_code != 200:
        raise SystemExit(
            f"generation failed ({gen_resp.status_code}): {gen_resp.text[:800]}"
        )
    text = (gen_resp.json()["results"][0].get("generated_text") or "").strip()
    print(f"OK generation model={model_id}: {text!r}")


if __name__ == "__main__":
    main()
