# lab05_watsonx_rag

Assemble RAG on **IBM watsonx**: UI-managed **in-memory** vector index
(course PDFs) + lab code for **retrieve → rerank → generate** (CLI).

## Flow

1. **Corpus (UI)** — create an in-memory vector index in the project; upload
   lesson PDFs; embed with multilingual-e5-large; chunk/overlap/split-pages as
   configured in the UI; UI reranker **off**; top-k set in the index settings.
2. **Code** — query that index, rerank hits with a watsonx reranker model,
   generate a grounded answer with Granite (or whatever `WATSONX_MODEL_ID` is).

```bash
uv run python -m lab05_watsonx_rag.check
uv run python -m lab05_watsonx_rag.chat "Маленький vs большой чанк?"
uv run python -m lab05_watsonx_rag.chat   # thin loop, no chat memory
```

## Layout

| Module | Role |
|--------|------|
| `client.py` | SDK `APIClient` |
| `config.py` | env → `Settings` |
| `retrieve.py` | vector-index query → passages |
| `rerank.py` | cross-encoder rerank |
| `generate.py` | grounded generation |
| `chat.py` | CLI glue |
| `check.py` | SDK smoke chat call |

## `.env` (repo root)

Copy from [`.env.example`](./.env.example). All numeric knobs come from env
(no magic numbers in the pipeline).

Prod UI: [dataplatform.cloud.ibm.com](https://dataplatform.cloud.ibm.com/) —
vector index id from the asset; ML URL + project id from
[Developer Access](https://dataplatform.cloud.ibm.com/developer-access?context=wx).

## Notes

- Corpus is managed in the watsonx UI; the lab downloads the index
  attachment (chunk text + embeddings), embeds the query with the same
  model, and ranks by the index distance metric.
- Local FAISS/Chroma DIY stores, n8n, chat memory, Shared Client watsonx:
  later.
