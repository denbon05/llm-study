"""Build an authenticated watsonx ``APIClient`` for embeddings."""

from __future__ import annotations

import logging

from ibm_watsonx_ai import APIClient, Credentials

from lab06_raw_rag import config

logger = logging.getLogger(__name__)


def make_api_client(settings: config.Settings) -> APIClient:
    """Return an ``APIClient`` scoped to the configured project."""
    logger.info("Creating watsonx APIClient url=%s", settings.url)
    credentials = Credentials(url=settings.url, api_key=settings.api_key)
    client = APIClient(credentials)
    client.set.default_project(settings.project_id)
    logger.info("APIClient ready project_id=%s", settings.project_id)
    return client
