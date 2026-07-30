"""Similarity search over a watsonx vector-index asset."""

from __future__ import annotations

import gzip
import json
import logging
import math
from typing import Any

from ibm_watsonx_ai import APIClient
from ibm_watsonx_ai.foundation_models import Embeddings
from ibm_watsonx_ai.foundation_models.utils import VectorIndexes

from lab05_watsonx_rag.client import (
    attachment_href,
    platform_url,
    request_headers,
)
from lab05_watsonx_rag.types import Passage

logger = logging.getLogger(__name__)

# Process-local cache: index_id -> (chunks, embedding_model_id, distance_metric)
_INDEX_CACHE: dict[str, tuple[list[dict[str, Any]], str, str]] = {}


def _require_project_id(api_client: APIClient) -> str:
    project_id = api_client.default_project_id
    if not project_id:
        raise ValueError("APIClient has no default_project_id")
    return project_id


def _source_from_metadata(metadata: dict[str, Any]) -> str | None:
    """Best-effort document label from chunk metadata."""
    pdf = metadata.get("pdf") if isinstance(metadata.get("pdf"), dict) else {}
    info = pdf.get("info") if isinstance(pdf.get("info"), dict) else {}
    for key in ("Title", "title"):
        value = info.get(key)
        if value:
            return str(value)
    for key in ("document_name", "source", "filename", "name"):
        value = metadata.get(key)
        if value and value != "dataAsset.objectKey":
            return str(value)
    return None


def _distance(metric: str, left: list[float], right: list[float]) -> float:
    """Distance between two vectors for the given metric name."""
    if len(left) != len(right):
        raise ValueError(
            f"embedding size mismatch: {len(left)} vs {len(right)}"
        )
    name = metric.strip().lower()
    if name in {"l2", "euclidean"}:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))
    if name == "cosine":
        dot = sum(a * b for a, b in zip(left, right))
        na = math.sqrt(sum(a * a for a in left))
        nb = math.sqrt(sum(b * b for b in right))
        if na == 0.0 or nb == 0.0:
            return 1.0  # max distance when a vector has no magnitude
        return 1.0 - (dot / (na * nb))  # cosine distance in [0, 1]
    raise ValueError(f"unsupported distance_metric: {metric!r}")


def _query_text_for_model(model_id: str, query: str) -> str:
    """Format query text for models that expect an E5-style prefix."""
    if "e5" in model_id.lower():
        return f"query: {query}"
    return query


def _load_index(
    api_client: APIClient,
    index_id: str,
) -> tuple[list[dict[str, Any]], str, str]:
    """Download vector-index attachment chunks + settings used for search."""
    cached = _INDEX_CACHE.get(index_id)
    if cached is not None:
        logger.info(
            "Using cached vector index %s (%d chunks)", index_id, len(cached[0])
        )
        return cached

    project_id = _require_project_id(api_client)
    headers = request_headers(api_client)
    details = VectorIndexes(api_client=api_client).get_details(index_id)
    settings = details.get("settings") or {}
    embedding_model_id = settings.get("embedding_model_id")
    distance_metric = settings.get("distance_metric") or "L2"  # platform default
    if not embedding_model_id:
        raise RuntimeError(
            f"vector index {index_id} has no settings.embedding_model_id"
        )

    asset_url = f"{platform_url(api_client)}/v2/assets/{index_id}"
    asset_resp = api_client.httpx_client.get(
        asset_url,
        params={"project_id": project_id},
        headers=headers,
    )
    if asset_resp.status_code >= 400:  # HTTP error
        raise RuntimeError(
            f"asset fetch failed ({asset_resp.status_code}): {asset_resp.text}"
        )
    attachments = asset_resp.json().get("attachments") or []
    if not attachments:
        raise RuntimeError(f"vector index {index_id} has no attachments")

    # Chunk blob is stored in the first (and only) attachment.
    att_id = attachments[0]["id"]
    att_resp = api_client.httpx_client.get(
        attachment_href(api_client, index_id, att_id),
        params={"project_id": project_id},
        headers=headers,
    )
    if att_resp.status_code >= 400:  # HTTP error
        raise RuntimeError(
            f"attachment meta failed ({att_resp.status_code}): {att_resp.text}"
        )
    signed_url = att_resp.json().get("url")
    if not signed_url:
        raise RuntimeError(f"attachment {att_id} has no download url")

    logger.info("Downloading vector index attachment %s", att_id)
    blob_resp = api_client.httpx_client.get(signed_url)
    if blob_resp.status_code >= 400:  # HTTP error
        raise RuntimeError(
            f"attachment download failed ({blob_resp.status_code})"
        )
    chunks = json.loads(gzip.decompress(blob_resp.content))
    if not isinstance(chunks, list) or not chunks:
        raise RuntimeError(f"vector index {index_id} attachment is empty")

    logger.info(
        "Loaded %d chunks model=%s metric=%s",
        len(chunks),
        embedding_model_id,
        distance_metric,
    )
    packed = (chunks, str(embedding_model_id), str(distance_metric))
    _INDEX_CACHE[index_id] = packed
    return packed


def search(
    api_client: APIClient,
    index_id: str,
    query: str,
    *,
    limit: int,
) -> list[Passage]:
    """Return up to ``limit`` passages for ``query`` from ``index_id``."""
    query = query.strip()
    if not query:
        raise ValueError("query must be non-empty")
    if limit < 1:
        raise ValueError("limit must be >= 1")

    chunks, embedding_model_id, distance_metric = _load_index(
        api_client, index_id
    )
    logger.info(
        "Embedding query with %s; ranking top %d by %s",
        embedding_model_id,
        limit,
        distance_metric,
    )
    embedder = Embeddings(model_id=embedding_model_id, api_client=api_client)
    query_vec = embedder.embed_query(
        _query_text_for_model(embedding_model_id, query)
    )

    candidates: list[tuple[float, dict[str, Any]]] = []
    for chunk in chunks:
        embedding = chunk.get("embedding")
        if not isinstance(embedding, list):
            continue
        dist = _distance(distance_metric, query_vec, embedding)
        candidates.append((dist, chunk))
    # sort candidates by distance
    candidates.sort(key=lambda item: item[0])

    passages: list[Passage] = []
    for dist, chunk in candidates[:limit]:
        text = str(chunk.get("content") or "").strip()
        if not text:
            continue
        metadata = (
            chunk.get("metadata")
            if isinstance(chunk.get("metadata"), dict)
            else {}
        )
        passages.append(
            Passage(
                text=text,
                score=dist,
                source=_source_from_metadata(metadata),
                metadata=dict(metadata),
            )
        )

    logger.info("Retrieved %d passage(s)", len(passages))
    return passages
