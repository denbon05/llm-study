# lab03_rag_pipeline

RAG / Vertex AI Search pipeline experiments (fixtures + compose stack).

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the RAG flow, auth, and component map.

## Run (from repo root)

```bash
make up                    # n8n + workflow-api
make gc-auth               # ADC for GCP APIs
```

- n8n: http://localhost:5678
- workflow-api: http://localhost:28000

### Chat

n8n → `POST http://workflow-api:8000/chat` body `{"message":"..."}`

Needs ADC + `.env` (`GEMINI_API_KEY`, `GCP_*`).

### Embed / index

```bash
uv run python -m lab03_rag_pipeline.embedding
uv run python -m lab03_rag_pipeline.embedding --from-cache
```

GCS `.md` → Gemini embeddings → import into Vertex AI Search (ADC required).
