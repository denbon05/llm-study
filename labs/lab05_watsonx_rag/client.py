"""Build an authenticated watsonx ``APIClient``."""

from __future__ import annotations

import logging
from typing import Any

from ibm_watsonx_ai import APIClient, Credentials

from lab05_watsonx_rag.config import Settings

logger = logging.getLogger(__name__)


def make_api_client(settings: Settings) -> APIClient:
    """Return an ``APIClient`` scoped to the configured project."""
    logger.info("Creating watsonx APIClient url=%s", settings.url)
    credentials = Credentials(url=settings.url, api_key=settings.api_key)
    client = APIClient(credentials)
    client.set.default_project(settings.project_id)
    logger.info("APIClient ready project_id=%s", settings.project_id)
    return client


def request_headers(api_client: APIClient) -> dict[str, Any]:
    """Auth headers for platform HTTP calls made through the SDK client."""
    return api_client._get_headers()


def platform_url(api_client: APIClient) -> str:
    """Base dataplatform URL used for asset APIs."""
    return api_client._href_definitions._get_platform_url_if_exists()


def attachment_href(
    api_client: APIClient, asset_id: str, attachment_id: str
) -> str:
    """URL for one asset attachment metadata record."""
    return api_client._href_definitions.get_attachment_href(
        asset_id, attachment_id
    )
