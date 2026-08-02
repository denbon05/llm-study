# LLM dev playground

Sandbox for LLM experiments and learning. Each experiment lives under `labs/`
as an importable package (`lab01_…`, `shared`, …).

## Prerequisites

- [uv](https://docs.astral.sh/uv/) — Python deps and scripts
- [Podman](https://podman.io/) + `podman-compose` — only if to use `make up` / Compose labs

```bash
brew install uv podman podman-compose
```

## Setup

```bash
uv sync
```

Shared tooling at the repo root (`Makefile`, `compose.yml`, etc.) is optional — use only when a lab needs it.

## Labs

| Lab | Description |
|-----|-------------|
| [`lab01_gcp_agent_tools`](labs/lab01_gcp_agent_tools/) | AI agent scripts and GCP experimental tools |
| [`lab02_intent_model_bakeoff`](labs/lab02_intent_model_bakeoff/) | Compare Gemini models as an intent detector |
| [`lab03_rag_pipeline`](labs/lab03_rag_pipeline/) | RAG / Vertex AI Search + n8n workflow |
| [`lab04_intent_detection`](labs/lab04_intent_detection/) | Multi-provider intent detection bakeoff |
| [`lab05_watsonx_rag`](labs/lab05_watsonx_rag/) | watsonx in-memory RAG (retrieve → rerank → generate) |
| [`lab06_raw_rag`](labs/lab06_raw_rag/) | DIY raw RAG (chunk → embed → local cosine search) |

Each lab has its own README (and `.env.example` when it needs secrets). Put secrets in a root `.env` or a lab-local `.env`.

Run modules from the repo root, e.g. `uv run python -m lab04_intent_detection.bakeoff`.

Shared helpers: `labs/shared/` (`shared.client`, `shared.logging`).
