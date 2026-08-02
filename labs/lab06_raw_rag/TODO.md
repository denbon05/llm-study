# lab06_raw_rag — agent requirements

DIY retrieval: own chunking, watsonx embeddings only, local
`chunks.json` + `embeddings.npy`, brute-force cosine search. Contrast:
[lab05](../lab05_watsonx_rag/) uses a managed watsonx vector index.

**Out of scope:** FAISS/Chroma, generate/rerank, lab05/shared watsonx helpers,
local embedding models, cloud vector DBs.

## Hard requirements

- Thin lab06 `client.py` + `config.py`; knobs in `constants.py`; auth from root
  `.env` (`WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`)
- DIY store: ordered chunks + `float32` matrix, row `i` ↔ chunk `i`; `data/`
  gitignored; `save_store` / `load_store`
- CLIs: `ingest`, `search` → citations `{text, source, score}`
- One `EMBEDDING_MODEL_ID` for ingest and search; `PASSAGE_PREFIX` /
  `QUERY_PREFIX` (E5 defaults; empty for most other models)
- Search: cosine similarity, sort descending, `top_k` then `min_score`
- English `corpus/*.md` (2–4 short files)
- Logging, docstrings, no magic numbers (use `constants.py`)

See [README](./README.md) for run commands, layout, and verification.
Values: see `constants.py`.

## Pitfalls

- **Row alignment** — one ingest pass; rebuild after corpus/chunking changes
- **Wrong/missing prefixes** — E5 needs `passage:` / `query:`; don’t mix models
- **`min_score`** — retune when changing models; too low → junk hits
- **Sort ascending** — higher cosine is better → sort **descending**
