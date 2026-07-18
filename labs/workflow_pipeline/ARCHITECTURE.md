# workflow_pipeline architecture

RAG lab: index Hexlet help articles into Vertex AI Search, then answer questions via a FastAPI endpoint (typically triggered from n8n).

## System overview

```mermaid
flowchart TB
    subgraph offline["Offline indexing (embedding.py)"]
        GCS["GCS bucket\nHexlet help .md files"]
        GEMINI_EMB["Gemini API\ngemini-embedding-001\n768-d vectors"]
        CACHE["Local cache\n.embeddings_cache.jsonl"]
        VAS["Vertex AI Search\nstructured data store\n+ embedding_vector schema"]

        GCS -->|"load markdown + frontmatter"| EMB_SCRIPT["embedding.py"]
        EMB_SCRIPT -->|"embed docs (RETRIEVAL_DOCUMENT)"| GEMINI_EMB
        GEMINI_EMB --> EMB_SCRIPT
        EMB_SCRIPT -->|"save (--from-cache skips GCS+embed)"| CACHE
        EMB_SCRIPT -->|"create store / update schema / import"| VAS
    end

    subgraph online["Online chat (server.py + chat.py)"]
        N8N["n8n workflow\n:5678"]
        API["workflow-api\nFastAPI :8000"]
        CHAT["chat.py\nRAG pipeline"]
        GEMINI_CHAT["Gemini API\nchat model"]
        GEMINI_Q["Gemini API\nquery embedding"]

        N8N -->|"POST /chat\n{\"message\": \"...\"}"| API
        API --> CHAT
        CHAT -->|"embed question (RETRIEVAL_QUERY)"| GEMINI_Q
        CHAT -->|"vector + keyword search"| VAS
        VAS -->|"top hits (title, text, url)"| CHAT
        CHAT -->|"grounded prompt"| GEMINI_CHAT
        GEMINI_CHAT --> CHAT
        CHAT --> API
        API --> N8N
    end

    VAS -.->|"indexed docs used at query time"| CHAT
```

## Chat request flow (RAG)

```mermaid
sequenceDiagram
    actor User
    participant n8n
    participant API as workflow-api<br/>server.py
    participant Chat as chat.py
    participant Gemini as Gemini API
    participant Search as Vertex AI Search

    User->>n8n: question
    n8n->>API: POST /chat {"message": "..."}
    API->>Chat: answer(message)

    Chat->>Gemini: embed_content (RETRIEVAL_QUERY)
    Gemini-->>Chat: 768-d query vector

    Chat->>Search: search with embedding_vector<br/>+ hybrid ranking
    alt custom embedding search fails
        Chat->>Search: fallback text search
    end
    Search-->>Chat: document IDs

    loop each hit
        Chat->>Search: get_document (full text)
        Search-->>Chat: title, text, url
    end

    Chat->>Gemini: generate_content (context + question)
    Gemini-->>Chat: grounded reply

    Chat-->>API: {reply, sources}
    API-->>n8n: JSON response
    n8n-->>User: answer + citations
```

## Auth

```mermaid
flowchart LR
    GEMINI_KEY["GEMINI_API_KEY"] -->|"embeddings + chat"| Gemini["Gemini API"]
    ADC["ADC\nmake gc-auth"] -->|"GCS read, Discovery Engine"| GCP["Google Cloud"]
```

| Credential | Used for |
|---|---|
| `GEMINI_API_KEY` | Gemini embeddings (`embedding.py`, query embed) and chat generation (`chat.py`) |
| ADC (`make gc-auth`) | GCS bucket reads, Vertex AI Search create/import/search |

## Components

| File | Role |
|---|---|
| `embedding.py` | Offline job: GCS → Gemini embeddings → Vertex AI Search data store |
| `chat.py` | RAG logic: embed query → search KB → grounded Gemini answer |
| `server.py` | FastAPI wrapper: `POST /chat` |
| `constants.py` | Shared model names, embedding dims, field names, paths |
| `compose.yml` | Runs `workflow-api` + n8n on Docker network |

## Local run

```bash
make up                    # n8n + workflow-api
make gc-auth               # ADC for GCP APIs
uv run python labs/workflow_pipeline/embedding.py
uv run python labs/workflow_pipeline/embedding.py --from-cache
```

- n8n: http://localhost:5678
- workflow-api: http://localhost:28000
- n8n calls: `POST http://workflow-api:8000/chat` with body `{"message":"..."}`
