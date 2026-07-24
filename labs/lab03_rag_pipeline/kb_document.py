"""Hexlet KB document contract shared by offline index and online chat.

Owns field names and small projections so rename/shape changes stay local.
"""

from __future__ import annotations

from typing import Any

from lab03_rag_pipeline import constants

# Structured-store / cache field names (writer + reader contract)
ID = "id"
TITLE = "title"
URL = "url"
TEXT = "text"
CATEGORY = "category"
SOURCE_PATH = "source_path"
GCS_URI = "gcs_uri"
EMBEDDING_VECTOR = constants.EMBED_FIELD


def make_doc(
    *,
    id: str,
    title: str,
    text: str,
    source_path: str,
    url: str = "",
    category: str = "",
    gcs_uri: str = "",
) -> dict[str, Any]:
    """Build a pre-embedding KB document dict."""
    return {
        ID: id,
        TITLE: title,
        URL: url,
        TEXT: text,
        CATEGORY: category,
        SOURCE_PATH: source_path,
        GCS_URI: gcs_uri,
    }


def import_json(doc: dict[str, Any]) -> dict[str, Any]:
    """Payload fields for Vertex AI Search structured import."""
    return {
        TITLE: doc[TITLE],
        URL: doc[URL],
        CATEGORY: doc[CATEGORY],
        TEXT: doc[TEXT],
        SOURCE_PATH: doc[SOURCE_PATH],
        GCS_URI: doc.get(GCS_URI, ""),
        EMBEDDING_VECTOR: doc[EMBEDDING_VECTOR],
    }


def schema_properties() -> dict[str, Any]:
    """JSON Schema ``properties`` for the structured store."""
    return {
        TITLE: {"type": "string", "keyPropertyMapping": "title"},
        URL: {"type": "string"},
        CATEGORY: {"type": "string"},
        TEXT: {"type": "string"},
        SOURCE_PATH: {"type": "string"},
        GCS_URI: {"type": "string"},
        EMBEDDING_VECTOR: {
            "type": "array",
            "keyPropertyMapping": "embedding_vector",
            "dimension": constants.EMBED_DIMS,
            "items": {"type": "number"},
        },
    }


def hit_from_stored(doc_id: str, fields: dict[str, Any]) -> dict[str, Any]:
    """Project stored/fetched fields into a chat retrieval hit."""
    return {
        ID: doc_id,
        TITLE: fields.get(TITLE) or doc_id,
        TEXT: fields.get(TEXT) or "",
        URL: fields.get(URL) or "",
    }


def prompt_chunk(hit: dict[str, Any], index: int) -> str:
    """One grounded-context block for the chat prompt."""
    return f"[{index}] {hit[TITLE]}\n{hit[TEXT]}\nSource: {hit[URL]}"


def sources_entry(hit: dict[str, Any]) -> dict[str, str]:
    """Citation entry for the /chat response."""
    return {ID: hit[ID], TITLE: hit[TITLE], URL: hit[URL]}
