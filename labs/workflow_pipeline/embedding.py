"""
Index Hexlet help `.md` from GCS into Vertex AI Search (custom embeddings).

Env: GCP_PROJECT_ID, GEMINI_API_KEY, GCP_DATA_STORE_ID, GCS_KB_BUCKET
Auth: Gemini via GEMINI_API_KEY; GCS/Discovery Engine via ADC (`make gc-auth`)

  uv run python labs/workflow_pipeline/embedding.py
  uv run python labs/workflow_pipeline/embedding.py --from-cache
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import google.auth
from dotenv import load_dotenv
from google import genai
from google.api_core import exceptions as gcp_exceptions
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import discoveryengine_v1 as discoveryengine
from google.cloud import storage
from google.genai import types

import constants
import kb_document as kb

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

ADC_HINT = """\
Need Application Default Credentials (API keys are rejected).

  make gc-auth
  uv run python labs/workflow_pipeline/embedding.py --from-cache
"""

IAM_HINT = """\
ADC identity lacks Discovery Engine write IAM (create/import/schema).
Grant Discovery Engine Admin to the impersonated SA, then re-run
with --from-cache. Use a structured JSONL store (not CONTENT_REQUIRED).
"""


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"Missing required env var: {name}")
    return value


def _require_adc() -> None:
    """Fail fast if ADC is missing (GCS + Discovery Engine)."""
    logger.info("Checking Application Default Credentials")
    try:
        google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    except DefaultCredentialsError:
        raise SystemExit(ADC_HINT) from None
    logger.info("ADC OK")


def _parse_frontmatter(
    raw: str, *, source: str = ""
) -> tuple[dict[str, str], str, bool]:
    """Split YAML frontmatter and markdown body.

    Returns (meta, body, frontmatter_ok). frontmatter_ok is False when fences
    are missing/broken so callers can avoid duplicate field warnings.
    """
    # Expected shape:
    #   ---\n
    #   title: ...\n
    #   source_url: ...\n
    #   ---\n
    #   markdown body...
    label = source or "<unknown>"
    if not raw.startswith("---"):
        logger.warning(
            "%s: no frontmatter fence (---); title/source_url/category unused",
            label,
        )
        return {}, raw.strip(), False
    # maxsplit=2 → [before first ---, frontmatter block, body after second ---]
    parts = raw.split("---", 2)
    if len(parts) < 3:
        # Missing closing ---; treat whole file as body with no meta.
        logger.warning(
            "%s: opening --- without closing ---; frontmatter ignored",
            label,
        )
        return {}, raw.strip(), False
    meta: dict[str, str] = {}
    # parts[1] = YAML between the two --- fences
    for line in parts[1].strip().splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)  # split once so URLs keep "https:..."
        meta[key.strip()] = value.strip().strip('"')
    # parts[2] = markdown after the closing ---
    return meta, parts[2].strip(), True


def _doc_id_from_object_name(object_name: str) -> str:
    """GCS object path → Discovery Engine document id (no `/`)."""
    stem = (
        object_name[: -len(".md")]
        if object_name.endswith(".md")
        else object_name
    )
    safe = re.sub(r"[^a-zA-Z0-9-]", "-", stem).strip("-").lower()
    return safe[:63]


def load_markdown_docs_from_gcs(
    project_id: str, bucket_name: str
) -> list[dict]:
    """List and download `.md` articles from a GCS bucket."""
    logger.info("Listing markdown from gs://%s/", bucket_name)
    client = storage.Client(project=project_id)
    docs: list[dict] = []
    for blob in client.list_blobs(bucket_name):
        name = blob.name
        if not name.endswith(".md") or name.endswith("/"):
            continue  # Skip non-.md files and directories
        if Path(name).name.upper() == "INDEX.MD":
            continue  # Skip summary file

        meta, body, frontmatter_ok = _parse_frontmatter(
            blob.download_as_text(encoding="utf-8"), source=name
        )
        if not body:
            logger.warning("Skipping empty body: %s", name)
            continue
        if frontmatter_ok:
            if not meta.get("source_url"):
                logger.warning(
                    "%s: missing source_url; chat citations will have no link",
                    name,
                )
            if not meta.get("title"):
                logger.warning(
                    "%s: missing title; falling back to filename",
                    name,
                )

        docs.append(
            kb.make_doc(
                id=_doc_id_from_object_name(name),
                title=meta.get("title") or Path(name).stem,
                url=meta.get("source_url", ""),
                category=meta.get("category", ""),
                text=body,
                source_path=name,
                gcs_uri=f"gs://{bucket_name}/{name}",
            )
        )

    # Stable order for logs/cache diffs; search import does not require it.
    docs.sort(key=lambda d: d[kb.SOURCE_PATH])
    logger.info("Loaded %d markdown docs from gs://%s/", len(docs), bucket_name)
    return docs


def embed_docs(docs: list[dict], api_key: str) -> list[dict]:
    """Attach a 768-d Gemini embedding to each doc."""
    logger.info(
        "Embedding %d docs with %s (%d dims)",
        len(docs),
        constants.EMBED_MODEL,
        constants.EMBED_DIMS,
    )
    client = genai.Client(api_key=api_key)
    embedded: list[dict] = []
    for i, doc in enumerate(docs, start=1):
        logger.info("[%d/%d] embed %s", i, len(docs), doc[kb.SOURCE_PATH])
        response = client.models.embed_content(
            model=constants.EMBED_MODEL,
            contents=doc[kb.TEXT],
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=constants.EMBED_DIMS,
                title=doc[kb.TITLE],
            ),
        )
        values = list(response.embeddings[0].values)
        if len(values) != constants.EMBED_DIMS:
            raise RuntimeError(
                f"Expected {constants.EMBED_DIMS} dims, got {len(values)} "
                f"for {doc[kb.ID]}"
            )
        embedded.append({**doc, kb.EMBEDDING_VECTOR: values})
    logger.info("Finished embedding %d docs", len(embedded))
    return embedded


def save_cache(docs: list[dict], path: Path = constants.CACHE_PATH) -> None:
    """Write embedded docs as JSONL for --from-cache reruns."""
    logger.info("Writing cache (%d docs) → %s", len(docs), path)
    with path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
    logger.info("Cached %d embedded docs → %s", len(docs), path)


def load_cache(path: Path = constants.CACHE_PATH) -> list[dict]:
    """Load previously embedded docs from JSONL cache."""
    logger.info("Loading embedded docs from cache %s", path)
    if not path.is_file():
        raise SystemExit(f"No cache at {path}. Run without --from-cache first.")
    docs = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not docs:
        raise SystemExit(f"Cache is empty: {path}")
    logger.info("Loaded %d docs from cache", len(docs))
    return docs


def ensure_structured_data_store(project_id: str, data_store_id: str) -> None:
    """Use existing store or create a structured (NO_CONTENT) one."""
    logger.info("Ensuring structured data store %s", data_store_id)
    client = discoveryengine.DataStoreServiceClient()
    parent = (
        f"projects/{project_id}/locations/{constants.LOCATION}/collections/"
        f"default_collection"
    )
    name = f"{parent}/dataStores/{data_store_id}"
    blocked = {
        discoveryengine.DataStore.ContentConfig.CONTENT_REQUIRED,
        discoveryengine.DataStore.ContentConfig.PUBLIC_WEBSITE,
        discoveryengine.DataStore.ContentConfig.GOOGLE_WORKSPACE,
    }
    try:
        existing = client.get_data_store(name=name)
        logger.info(
            "Using data store %s (content_config=%s)",
            data_store_id,
            existing.content_config.name,
        )
        if existing.content_config in blocked:
            raise SystemExit(
                f"Data store {data_store_id} is unstructured "
                f"({existing.content_config.name}). "
                "Set GCP_DATA_STORE_ID to a structured JSONL store."
            )
        return
    except gcp_exceptions.NotFound:
        logger.info("Data store %s not found; will create", data_store_id)

    logger.info("Creating structured data store %s…", data_store_id)
    try:
        operation = client.create_data_store(
            request=discoveryengine.CreateDataStoreRequest(
                parent=parent,
                data_store_id=data_store_id,
                data_store=discoveryengine.DataStore(
                    display_name="Hexlet KB (custom embeddings)",
                    industry_vertical=discoveryengine.IndustryVertical.GENERIC,
                    solution_types=[
                        discoveryengine.SolutionType.SOLUTION_TYPE_SEARCH
                    ],
                    content_config=(
                        discoveryengine.DataStore.ContentConfig.NO_CONTENT
                    ),
                ),
            )
        )
    except gcp_exceptions.PermissionDenied as exc:
        raise SystemExit(f"{exc}\n\n{IAM_HINT}") from None
    created = operation.result(timeout=600)
    logger.info("Created data store: %s", created.name)


def purge_all_documents(project_id: str, data_store_id: str) -> None:
    """Clear the branch so embedding keyPropertyMapping can be set."""
    client = discoveryengine.DocumentServiceClient()
    parent = client.branch_path(
        project=project_id,
        location=constants.LOCATION,
        data_store=data_store_id,
        branch="default_branch",
    )
    logger.info("Purging all documents in %s…", data_store_id)
    try:
        operation = client.purge_documents(
            request=discoveryengine.PurgeDocumentsRequest(
                parent=parent,
                filter="*",
                force=True,
            )
        )
    except gcp_exceptions.PermissionDenied as exc:
        raise SystemExit(f"{exc}\n\n{IAM_HINT}") from None
    response = operation.result(timeout=600)
    logger.info(
        "Purge finished. purge_count=%s",
        getattr(response, "purge_count", None),
    )


def import_documents(
    project_id: str, data_store_id: str, docs: list[dict]
) -> None:
    """Inline-import structured docs including embedding_vector."""
    client = discoveryengine.DocumentServiceClient()
    parent = client.branch_path(
        project=project_id,
        location=constants.LOCATION,
        data_store=data_store_id,
        branch="default_branch",
    )
    documents = [
        discoveryengine.Document(
            id=doc[kb.ID],
            json_data=json.dumps(kb.import_json(doc), ensure_ascii=False),
        )
        for doc in docs
    ]
    logger.info(
        "Importing %d documents into %s…", len(documents), data_store_id
    )
    try:
        operation = client.import_documents(
            request=discoveryengine.ImportDocumentsRequest(
                parent=parent,
                inline_source=discoveryengine.ImportDocumentsRequest.InlineSource(
                    documents=documents,
                ),
                reconciliation_mode=(
                    discoveryengine.ImportDocumentsRequest.ReconciliationMode.INCREMENTAL
                ),
            )
        )
    except gcp_exceptions.PermissionDenied as exc:
        raise SystemExit(f"{exc}\n\n{IAM_HINT}") from None
    response = operation.result(timeout=600)
    error_samples = getattr(response, "error_samples", None) or []
    logger.info("Import finished. error_samples=%d", len(error_samples))
    for err in error_samples[:5]:
        logger.warning("Import error sample: %s", err)


def update_embedding_schema(project_id: str, data_store_id: str) -> bool:
    """Map embedding_vector as key property. False if docs already exist."""
    client = discoveryengine.SchemaServiceClient()
    schema_name = (
        f"projects/{project_id}/locations/{constants.LOCATION}/collections/"
        f"default_collection/dataStores/{data_store_id}/schemas/default_schema"
    )
    json_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": kb.schema_properties(),
    }
    logger.info("Updating data store schema for custom embeddings…")
    try:
        operation = client.update_schema(
            request=discoveryengine.UpdateSchemaRequest(
                schema=discoveryengine.Schema(
                    name=schema_name,
                    json_schema=json.dumps(json_schema),
                ),
                allow_missing=True,
            )
        )
        operation.result(timeout=600)
    except gcp_exceptions.InvalidArgument as exc:
        logger.warning("Schema update blocked while docs exist: %s", exc)
        return False
    logger.info(
        "Schema updated. Field `%s` mapped as embedding_vector (%d dims)",
        kb.EMBEDDING_VECTOR,
        constants.EMBED_DIMS,
    )
    return True


def prepare_store_and_import(
    project_id: str, data_store_id: str, docs: list[dict]
) -> None:
    """Ensure schema, purge if needed, then import docs+vectors."""
    logger.info(
        "Preparing store %s and importing %d docs", data_store_id, len(docs)
    )
    ensure_structured_data_store(project_id, data_store_id)
    if not update_embedding_schema(project_id, data_store_id):
        logger.info("Schema blocked by existing docs; purging then retrying")
        purge_all_documents(project_id, data_store_id)
        if not update_embedding_schema(project_id, data_store_id):
            raise SystemExit(
                "Could not set embedding_vector schema even after purge."
            )
    import_documents(project_id, data_store_id, docs)
    logger.info("Store prepare + import complete")


def index_kb(
    *,
    from_cache: bool,
    project_id: str,
    data_store_id: str,
    api_key: str | None = None,
    bucket: str | None = None,
    require_adc: Callable[[], None] | None = None,
    load_cached: Callable[[], list[dict]] | None = None,
    load_docs: Callable[[str, str], list[dict]] | None = None,
    embed: Callable[[list[dict], str], list[dict]] | None = None,
    save: Callable[[list[dict]], None] | None = None,
    prepare_and_import: (Callable[[str, str, list[dict]], None] | None) = None,
) -> list[dict[str, Any]]:
    """Run the full offline indexing pipeline into Vertex AI Search.

    Owns from-cache vs GCS+embed+cache, then store prepare/import.
    Optional callables are seams for tests; production uses module defaults.
    """
    require_adc_fn = require_adc or _require_adc
    load_cached_fn = load_cached or load_cache
    load_docs_fn = load_docs or load_markdown_docs_from_gcs
    embed_fn = embed or embed_docs
    save_fn = save or save_cache
    prepare_fn = prepare_and_import or prepare_store_and_import

    logger.info(
        "Indexing pipeline started (from_cache=%s, data_store=%s)",
        from_cache,
        data_store_id,
    )

    if from_cache:
        embedded = load_cached_fn()
    else:
        if not api_key:
            raise SystemExit("Missing required env var: GEMINI_API_KEY")
        if not bucket:
            raise SystemExit("Missing required env var: GCS_KB_BUCKET")
        require_adc_fn()
        docs = load_docs_fn(project_id, bucket)
        if not docs:
            raise SystemExit(f"No .md objects in gs://{bucket}/")
        embedded = embed_fn(docs, api_key)
        save_fn(embedded)

    require_adc_fn()
    prepare_fn(project_id, data_store_id, embedded)
    logger.info("Done. Docs+vectors imported; /chat can query the data store.")
    return embedded


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help=f"Skip GCS load + embed; upload from {constants.CACHE_PATH.name}",
    )
    args = parser.parse_args(argv)

    load_dotenv(constants.REPO_ROOT / ".env")
    project_id = _require_env("GCP_PROJECT_ID")
    data_store_id = _require_env("GCP_DATA_STORE_ID")

    api_key = None if args.from_cache else _require_env("GEMINI_API_KEY")
    bucket = None if args.from_cache else _require_env("GCS_KB_BUCKET")
    index_kb(
        from_cache=args.from_cache,
        project_id=project_id,
        data_store_id=data_store_id,
        api_key=api_key,
        bucket=bucket,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
