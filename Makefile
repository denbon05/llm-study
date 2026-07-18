.PHONY: format

format:
	uv run ruff format .

up:
	docker compose up --remove-orphans

gc-auth:
	gcloud auth application-default login \
  --impersonate-service-account=agent-dev-study-sa@llm-dev-502208.iam.gserviceaccount.com
