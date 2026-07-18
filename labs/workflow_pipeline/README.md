# workflow_pipeline

Workflow / n8n pipeline experiments (fixtures + compose stack).

## Run infra

```bash
make up
```

- n8n: http://localhost:5678
- workflow-api: http://localhost:28000

### Chat

n8n → `POST http://workflow-api:8000/chat` body `{"message":"..."}`

Needs ADC (`make gc-auth`) + `.env` (`GEMINI_API_KEY`, `GCP_*`).

### Embed

```bash
uv run python labs/workflow_pipeline/embedding.py
uv run python labs/workflow_pipeline/embedding.py --from-cache
```

GCS `.md` → Gemini embeddings → Vertex AI Search data store (ADC required).
