# TODO FLOW

- [x] In GCP Cloud Storage, upload Hexlet help data (`.md` files in nested folders).
- [x] Embed docs with Gemini (`embedding.py`) — custom vectors for RAG.
- [x] Import those docs+embeddings into the Vertex AI Search data store
      (`GCP_DATA_STORE_ID`) and enable custom embedding search.
- [x] Chat via n8n → `workflow-api` `/chat`: search data store → LLM answer.
