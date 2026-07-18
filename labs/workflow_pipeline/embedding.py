"""
Offline indexing script: embed Hexlet help docs and import into the
Vertex AI Search data store (custom embeddings).

Env (see .env):
  GCP_API_KEY / ADC — auth for GCP SDKs
  GCP_PROJECT_ID
  GEMINI_API_KEY — Gemini Embedding API
  GCP_DATA_STORE_ID — Vertex AI Search data store (llm-dev-study)

Steps:
  1. Load .md files (from GCS or local)
  2. Create embeddings with a Gemini embedding model
  3. Import documents + vectors into GCP_DATA_STORE_ID
  4. Configure the data store to use the custom embedding field
"""


def main() -> None:
    print("HI")


if __name__ == "__main__":
    main()
