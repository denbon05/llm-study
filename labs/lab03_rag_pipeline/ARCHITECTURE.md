# lab03_rag_pipeline architecture

RAG lab: index Hexlet help articles into Vertex AI Search, then answer questions via a FastAPI endpoint (typically triggered from n8n).

## System overview

```mermaid
flowchart TB
    subgraph offline["Offline indexing - embedding.py"]
        GCS["GCS bucket<br/>Hexlet help .md files"]
        GEMINI_EMB["Gemini API<br/>gemini-embedding-001<br/>768-d vectors"]
        CACHE["Local cache<br/>.embeddings_cache.jsonl"]
        VAS["Vertex AI Search<br/>structured data store<br/>+ embedding_vector schema"]

        GCS -->|"load markdown + frontmatter"| EMB_SCRIPT["embedding.py"]
        EMB_SCRIPT -->|"embed docs RETRIEVAL_DOCUMENT"| GEMINI_EMB
        GEMINI_EMB --> EMB_SCRIPT
        EMB_SCRIPT -->|"save --from-cache skips GCS+embed"| CACHE
        EMB_SCRIPT -->|"create store / update schema / import"| VAS
    end

    subgraph online["Online chat - server.py + chat.py"]
        N8N["n8n workflow<br/>:5678"]
        API["workflow-api<br/>FastAPI :8000"]
        CHAT["chat.py<br/>RAG pipeline"]
        GEMINI_CHAT["Gemini API<br/>chat model"]
        GEMINI_Q["Gemini API<br/>query embedding"]

        N8N -->|"POST /chat"| API
        API --> CHAT
        CHAT -->|"embed question RETRIEVAL_QUERY"| GEMINI_Q
        CHAT -->|"vector + keyword search"| VAS
        VAS -->|"top hits title, text, url"| CHAT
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
    participant API as workflow-api / server.py
    participant Chat as chat.py
    participant Gemini as Gemini API
    participant Search as Vertex AI Search

    User->>n8n: question
    n8n->>API: POST /chat with message body
    API->>Chat: answer message

    Chat->>Gemini: embed_content RETRIEVAL_QUERY
    Gemini-->>Chat: 768-d query vector

    Chat->>Search: hybrid search embedding_vector
    alt custom embedding search fails
        Chat->>Search: fallback text search
    end
    Search-->>Chat: document IDs

    loop each hit
        Chat->>Search: get_document full text
        Search-->>Chat: title, text, url
    end

    Chat->>Gemini: generate_content context + question
    Gemini-->>Chat: grounded reply

    Chat-->>API: reply and sources
    API-->>n8n: JSON response
    n8n-->>User: answer + citations
```

## Auth

```mermaid
flowchart LR
    GEMINI_KEY["GEMINI_API_KEY"] -->|"embeddings + chat"| Gemini["Gemini API"]
    ADC["ADC<br/>make gc-auth"] -->|"GCS read, Discovery Engine"| GCP["Google Cloud"]
```

| Credential | Used for |
|---|---|
| `GEMINI_API_KEY` | Gemini embeddings (`embedding.py`, query embed) and chat generation (`chat.py`) |
| ADC (`make gc-auth`) | GCS bucket reads, Vertex AI Search create/import/search |

## Components

| File | Role |
|---|---|
| `embedding.py` | Offline job via `index_kb`: GCS → Gemini embeddings → Vertex AI Search |
| `kb_document.py` | Shared KB doc field names + projections (index import / chat hits) |
| `chat.py` | RAG logic: embed query → search KB → grounded Gemini answer |
| `server.py` | FastAPI wrapper: `POST /chat` |
| `constants.py` | Shared model names, embedding dims, field names, paths |
| `compose.yml` | Runs `workflow-api` + n8n on Docker network |

## ADRs

- **Own-side embeddings:** Hexlet help is prod-like `.md` (+ frontmatter). Vertex UI ingest is limited/quirky for Markdown, so we parse + embed in `embedding.py` and import structured docs instead of “connect bucket in console.”
- **Hybrid ranking:** Vertex mixes text `relevance_score` + vector `dotProduct` in one search call. An SLM re-ranker was considered but skipped — hybrid fits Vertex and works well enough here.
