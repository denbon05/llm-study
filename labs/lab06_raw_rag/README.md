# lab06_raw_rag

DIY “raw” RAG: you own chunking, local storage, and brute-force search; watsonx
is used **only** for embeddings. Build `data/chunks.json` + `data/embeddings.npy`
from `corpus/*.md`, then rank hits with cosine similarity. Contrast with
[lab05](../lab05_watsonx_rag/): there a managed vector index hosts corpus and
retrieval; here you implement those steps locally.

## Flow

```
corpus/*.md ─► chunk ─► embed (+ optional prefix) ─► data/chunks.json + .npy
query ─► embed (+ optional prefix) ─► cosine vs .npy ─► citations
```

```bash
uv run python -m lab06_raw_rag.ingest
uv run python -m lab06_raw_rag.search "Does RAG change model weights?"
```

## Layout

| Module | Role |
|--------|------|
| `config.py` | Env → watsonx auth `Settings` |
| `constants.py` | Chunk/search knobs, model id, prefixes, paths |
| `client.py` | Thin watsonx SDK wrapper for embeddings only |
| `chunker.py` | Fixed-size character chunking with overlap |
| `embed.py` | Batch embed via watsonx (`EMBEDDING_MODEL_ID`) |
| `store.py` | Read/write `chunks.json` + `embeddings.npy` |
| `search.py` | Brute-force cosine, `top_k`, `min_score` → citations |
| `ingest.py` | CLI: corpus → chunk → embed → persist |
| `corpus/*.md` | Tiny English source documents |

## `.env` (repo root)

See [`.env.example`](./.env.example): `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`,
`WATSONX_URL`. Pipeline knobs live in `constants.py`, not env.

## Notes

- `data/` is gitignored; rebuild with ingest from `corpus/`.
- Row `i` in `.npy` must align with chunk `i` in `chunks.json`.
- Default model is E5 with `PASSAGE_PREFIX` / `QUERY_PREFIX`; clear prefixes
  when swapping to Granite (or similar) and retune `MIN_SCORE`.
- No generate, rerank, lab05 imports, or FAISS/Chroma.

**Verify:** known-fact query → hit above `MIN_SCORE` from the expected file;
`quantum physics` → **0** hits after filtering.
