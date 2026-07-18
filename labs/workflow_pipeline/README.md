# workflow_pipeline

Workflow / n8n pipeline experiments (fixtures + compose stack).

## Run infra

From the repo root:

```bash
make up
# or: podman/docker compose up
```

- n8n: http://localhost:5678
- workflow-api: http://localhost:28000

### Chat (n8n → API)

HTTP Request node:

- URL: `http://workflow-api:8000/chat`
- Method: `POST`
- Body: `{ "message": "..." }`

### Embed (script, offline)

Custom Gemini embeddings → import into the Vertex AI Search data store:

```bash
uv run python labs/workflow_pipeline/embedding.py
```
