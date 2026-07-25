# lab05_tbd

Topic TBD — rename this package when the lab focus is clear.

## Tools used

- **IBM watsonx** (prod) — primary inference host via **project_id**
- **Groq** / **Yandex AI Studio** — backups if needed
- **Shared Client** (`shared.client`) — when the provider is on LiteLLM; otherwise call the host directly and keep the same telemetry shape

## Smoke-check watsonx

Prod UI: [dataplatform.cloud.ibm.com](https://dataplatform.cloud.ibm.com/) — copy ML URL + **project id** from [Developer Access](https://dataplatform.cloud.ibm.com/developer-access?context=wx).

Root `.env`:

```env
WATSONX_API_KEY=...
WATSONX_PROJECT_ID=...
WATSONX_URL=https://us-south.ml.cloud.ibm.com
# WATSONX_MODEL_ID=ibm/granite-3-8b-instruct
```

```bash
uv run python -m lab05_tbd.check
```

“Resource usage → Tokens” = consumed this month (not the cap). Lite ≈ **300k tokens/mo** — [Runtime plans](https://www.ibm.com/docs/en/watsonx/saas?topic=runtime-watsonxai-plans).

## watsonx RAG (Vertex AI Search–ish)

No single Vertex AI Search clone. Closest: **vector index → retrieve → generate** (Elasticsearch / watsonx.data Milvus optional).

- [RAG pattern](https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-rag.html?context=wx)
- [Vector indexes for grounding](https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-prompt-data-index.html?context=wx)
- [Create vector index via API](https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-api-vector-index.html?context=wx)
- [Embeddings](https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-embed-overview.html?context=wx)
- [Chat with documents](https://dataplatform.cloud.ibm.com/docs/content/wsj/analyze-data/fm-prompt-data.html?context=wx)
- [watsonx.ai API](https://cloud.ibm.com/apidocs/watsonx-ai)
- [watsonx.ai Python SDK docs](https://ibm.github.io/watsonx-ai-python-sdk/v1.6.0/index.html)
- [GenAI billing (RUs)](https://dataplatform.cloud.ibm.com/docs/content/wsj/getting-started/wxai-runtime-plans-genai.html?context=wx)
