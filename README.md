# LLM dev playground

## Setup

1. **Environment Variables (`.env`)**

```env
GEMINI_API_KEY=gemini-api-key
GH_TOKEN=your-github-personal-access-token
GOOGLE_CLOUD_PROJECT=project-id
```

2. **Google Cloud Auth** *(only needed for GCP services like Discovery Engine)*:
```bash
make gc-auth
```

3. **Install dependencies**
```bash
uv sync
```

## `gcp_agent_tools/`

Contains various AI agent scripts and experimental tools.
