# lab01_gcp_agent_tools

AI agent scripts and GCP experimental tools (Gemini, Discovery Engine, GitHub).

## Setup

Copy `.env.example` to `.env` (repo root or this folder) and fill in values.

For Discovery Engine / GCP services:

```bash
make gc-auth
```

## Scripts

```bash
uv run python -m lab01_gcp_agent_tools.get_gh_open_prs
uv run python -m lab01_gcp_agent_tools.llm_dev_study_assistant
```
