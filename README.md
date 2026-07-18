# LLM dev playground

Sandbox for LLM experiments and learning. Each experiment lives under `labs/`.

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
| [`gcp_agent_tools`](labs/gcp_agent_tools/) | AI agent scripts and GCP experimental tools |
| [`help_desk_prep`](labs/help_desk_prep/) | Compare Gemini models as an intent detector |
| [`workflow_pipeline`](labs/workflow_pipeline/) | Workflow / n8n pipeline experiments |

Each lab has its own README (and `.env.example` when it needs secrets). Put secrets in a root `.env` or a lab-local `.env`.
