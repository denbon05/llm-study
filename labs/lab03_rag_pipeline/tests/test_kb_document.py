"""Unit tests for kb_document projections (no GCP)."""

from __future__ import annotations

from lab03_rag_pipeline import constants
from lab03_rag_pipeline import kb_document as kb


def test_make_doc_and_import_json_round_trip_shape():
    doc = kb.make_doc(
        id="help-billing",
        title="Billing",
        text="body",
        source_path="help/billing.md",
        url="https://hexlet.io/help/billing",
        category="payments",
        gcs_uri="gs://bucket/help/billing.md",
    )
    doc[kb.EMBEDDING_VECTOR] = [0.1] * constants.EMBED_DIMS
    payload = kb.import_json(doc)
    assert payload[kb.TITLE] == "Billing"
    assert payload[kb.URL] == "https://hexlet.io/help/billing"
    assert payload[kb.TEXT] == "body"
    assert payload[kb.SOURCE_PATH] == "help/billing.md"
    assert payload[kb.GCS_URI] == "gs://bucket/help/billing.md"
    assert payload[kb.EMBEDDING_VECTOR] == doc[kb.EMBEDDING_VECTOR]
    assert kb.ID not in payload


def test_hit_prompt_and_sources():
    hit = kb.hit_from_stored(
        "doc-1",
        {kb.TITLE: "FAQ", kb.TEXT: "answer text", kb.URL: "https://ex/faq"},
    )
    assert hit == {
        kb.ID: "doc-1",
        kb.TITLE: "FAQ",
        kb.TEXT: "answer text",
        kb.URL: "https://ex/faq",
    }
    assert kb.prompt_chunk(hit, 1) == (
        "[1] FAQ\nanswer text\nSource: https://ex/faq"
    )
    assert kb.sources_entry(hit) == {
        kb.ID: "doc-1",
        kb.TITLE: "FAQ",
        kb.URL: "https://ex/faq",
    }


def test_schema_properties_include_embedding_mapping():
    props = kb.schema_properties()
    emb = props[kb.EMBEDDING_VECTOR]
    assert emb["keyPropertyMapping"] == "embedding_vector"
    assert emb["dimension"] == constants.EMBED_DIMS
