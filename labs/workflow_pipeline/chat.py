"""RAG: embed query → Vertex AI Search → Gemini answer."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.cloud import discoveryengine_v1 as discoveryengine_v1
from google.cloud import discoveryengine_v1alpha as discoveryengine
from google.genai import types

import constants

load_dotenv()

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"missing env: {name}")
    return value


def embed_query(text: str, api_key: str) -> list[float]:
    """Embed a user question (same model/dims as indexing)."""
    logger.info(
        "Embedding query (%d chars) with %s", len(text), constants.EMBED_MODEL
    )
    client = genai.Client(api_key=api_key)
    response = client.models.embed_content(
        model=constants.EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=constants.EMBED_DIMS,
        ),
    )
    values = list(response.embeddings[0].values)
    if len(values) != constants.EMBED_DIMS:
        raise ValueError(
            f"expected {constants.EMBED_DIMS} dims, got {len(values)}"
        )
    logger.info("Query embedding ready (%d dims)", len(values))
    return values


def _build_serving_config_path(project_id: str, data_store_id: str) -> str:
    """Build the Vertex AI Search serving-config path used for queries."""
    client = discoveryengine.SearchServiceClient()
    path = client.serving_config_path(
        project=project_id,
        location=constants.LOCATION,
        data_store=data_store_id,
        serving_config="default_search",
    )
    logger.info("Serving config path: %s", path)
    return path


def _fetch_document(
    project_id: str, data_store_id: str, doc_id: str
) -> dict[str, Any]:
    """Load full stored doc (search hits often omit struct fields)."""
    logger.info("Fetching full document %s", doc_id)
    client = discoveryengine_v1.DocumentServiceClient()
    name = client.document_path(
        project=project_id,
        location=constants.LOCATION,
        data_store=data_store_id,
        branch="default_branch",
        document=doc_id,
    )
    doc = client.get_document(name=name)
    data: dict[str, Any] = {"id": doc.id}
    if doc.struct_data:
        data.update(dict(doc.struct_data))
    if doc.json_data:
        data.update(json.loads(doc.json_data))
    return data


def search_kb(
    project_id: str,
    data_store_id: str,
    query: str,
    query_vector: list[float],
    *,
    page_size: int = 3,
) -> list[dict[str, Any]]:
    """Search KB; try custom vectors, else built-in search."""
    client = discoveryengine.SearchServiceClient()
    # Vertex AI Search needs an address where to search (data URL search endpoint)
    serving_config = _build_serving_config_path(project_id, data_store_id)

    def _search_ids(request: discoveryengine.SearchRequest) -> list[str]:
        """Run a search request and return matching document ids only."""
        # One Vertex AI Search API call per invocation — not one request per document.
        # client.search(request) returns ranked hits; we only keep their ids here.
        return [result.document.id for result in client.search(request)]

    try:
        # Prefer hybrid ranking: text relevance + custom embedding similarity.
        # Text side: Vertex scores the string query against each doc's text
        #   → relevance_score.
        # Vector side: query_vector vs each doc's stored embedding field
        #   → score is computed with Vertex's built-in dotProduct(...).
        # We do not loop documents in code; Vertex ranks them server-side.
        logger.info(
            "Searching KB with hybrid ranking (text + %s), page_size=%d",
            constants.EMBED_FIELD,
            page_size,
        )
        # Single hybrid search request: text query + query embedding + mix formula.
        doc_ids = _search_ids(
            discoveryengine.SearchRequest(
                serving_config=serving_config,
                query=query,
                page_size=page_size,
                # Tell Vertex which field holds doc vectors, and pass the query vector.
                embedding_spec=discoveryengine.SearchRequest.EmbeddingSpec(
                    embedding_vectors=[
                        discoveryengine.SearchRequest.EmbeddingSpec.EmbeddingVector(
                            field_path=constants.EMBED_FIELD,
                            vector=query_vector,
                        )
                    ]
                ),
                # Hybrid formula evaluated by Vertex (GCP side):
                #   relevance_score     = text match of `query` vs doc text
                #   dotProduct(field)   = vector match of query_vector vs doc embedding
                ranking_expression=(
                    f"0.5 * relevance_score + 0.5 * dotProduct({constants.EMBED_FIELD})"
                ),
            )
        )
        logger.info(
            "Hybrid search returned %d doc id(s): %s", len(doc_ids), doc_ids
        )
    except Exception as exc:
        if "embedding field path" not in str(exc).lower():
            raise
        # Custom embedding field missing/unavailable — fall back to text search.
        logger.warning(
            "Custom embedding field unavailable (%s); falling back to text search",
            exc,
        )
        doc_ids = _search_ids(
            discoveryengine.SearchRequest(
                serving_config=serving_config,
                query=query,
                page_size=page_size,
            )
        )
        logger.info(
            "Text search returned %d doc id(s): %s", len(doc_ids), doc_ids
        )

    # Top search matches, later filled with title/text/url for the LLM.
    hits: list[dict[str, Any]] = []
    for doc_id in doc_ids:
        # Search results are thin; fetch the full stored document fields.
        fields = _fetch_document(project_id, data_store_id, doc_id)
        hits.append(
            {
                "id": doc_id,
                "title": fields.get("title") or doc_id,
                "text": fields.get("text") or "",
                "url": fields.get("url") or "",
            }
        )
    logger.info(
        "Built %d hit(s) for LLM context: %s",
        len(hits),
        [h["title"] for h in hits],
    )
    return hits


def answer_with_context(
    question: str, hits: list[dict[str, Any]], api_key: str
) -> str:
    """Generate a short answer grounded in retrieved hits."""
    if not hits:
        logger.warning("No KB hits; returning empty-knowledge reply")
        return (
            "I could not find anything relevant in the Hexlet help "
            "knowledge base."
        )

    chunks = [
        f"[{i}] {hit['title']}\n{hit['text']}\nSource: {hit['url']}"
        for i, hit in enumerate(hits, start=1)
    ]
    context = "\n\n".join(chunks)
    prompt = (
        "You are a Hexlet support assistant. Answer ONLY from the connected "
        "knowledge base (the context below). Do not invent anything.\n"
        "In every answer, include a working link to the source article. "
        "Use the URL from the «Source:» line of the relevant context chunk "
        "(it comes from the document front-matter field «source URL»). "
        "Do not cite a filename or document id — those are not article URLs.\n"
        "If the answer is not in the knowledge base, honestly say "
        "«I don't know» and suggest writing to support@hexlet.io.\n"
        "Reply in the same language as the question.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    logger.info(
        "Generating answer with %s from %d context chunk(s)",
        constants.CHAT_MODEL,
        len(hits),
    )
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=constants.CHAT_MODEL,
        contents=prompt,
    )
    reply = (response.text or "").strip() or "No answer generated."
    logger.info("LLM reply ready (%d chars)", len(reply))
    return reply


def answer(message: str) -> dict[str, Any]:
    """Full RAG turn: embed → search → LLM reply + sources."""
    logger.info("RAG turn started (%d chars)", len(message))
    project_id = _require_env("GCP_PROJECT_ID")
    data_store_id = _require_env("GCP_DATA_STORE_ID")
    api_key = _require_env("GEMINI_API_KEY")

    query_vector = embed_query(message, api_key)
    hits = search_kb(project_id, data_store_id, message, query_vector)
    reply = answer_with_context(message, hits, api_key)
    logger.info("RAG turn finished with %d source(s)", len(hits))
    return {
        "reply": reply,
        "sources": [
            {"id": h["id"], "title": h["title"], "url": h["url"]} for h in hits
        ],
    }
