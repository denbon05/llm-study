"""Unit tests for index_kb orchestration with injected stubs (no GCP)."""

from __future__ import annotations

from lab03_rag_pipeline import embedding


def test_index_kb_from_cache_calls_prepare():
    cached = [{"id": "a", "title": "A"}]
    prepared: list[tuple] = []

    result = embedding.index_kb(
        from_cache=True,
        project_id="proj",
        data_store_id="store",
        require_adc=lambda: None,
        load_cached=lambda: cached,
        prepare_and_import=lambda p, s, docs: prepared.append((p, s, docs)),
    )

    assert result is cached
    assert prepared == [("proj", "store", cached)]


def test_index_kb_full_path_load_embed_save_import():
    docs = [{"id": "a", "text": "hi"}]
    embedded = [{"id": "a", "text": "hi", "embedding_vector": [0.1]}]
    saved: list[list] = []
    prepared: list[tuple] = []
    adc_calls = {"n": 0}

    def require_adc() -> None:
        adc_calls["n"] += 1

    result = embedding.index_kb(
        from_cache=False,
        project_id="proj",
        data_store_id="store",
        api_key="key",
        bucket="bucket",
        require_adc=require_adc,
        load_docs=lambda project_id, bucket: docs,
        embed=lambda d, key: embedded,
        save=lambda d: saved.append(d),
        prepare_and_import=lambda p, s, d: prepared.append((p, s, d)),
    )

    assert result is embedded
    assert saved == [embedded]
    assert prepared == [("proj", "store", embedded)]
    assert adc_calls["n"] == 2  # once before GCS, once before import
