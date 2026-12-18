# Common tasks. Run `make help` to list them.
# Variables can be overridden, e.g.  make eval ARGS="--tags common --runs 1"

PYTHON ?= python
API_PORT ?= 8000
UI_PORT ?= 8501
ARGS ?=

.DEFAULT_GOAL := help
.PHONY: help install ingest lock api ui web web-install web-test web-build demo test lint format check eval eval-dry eval-full try-llm clean

help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

install: ## Install the project and dev tools (editable)
	$(PYTHON) -m pip install -e ".[dev]"

ingest: ## Download the dataset and build data/processed/ (about 1 minute the first time)
	$(PYTHON) -m recommender.data.ingest

lock: ## Pin the API's runtime dependencies into requirements.txt (used by the Dockerfile)
	$(PYTHON) -m piptools compile pyproject.toml --output-file requirements.txt --strip-extras --quiet $(ARGS)

api: ## Run the API on http://localhost:8000 (docs at /docs)
	uvicorn api.main:app --reload --port $(API_PORT)

ui: ## Run the Streamlit UI on http://localhost:8501 (start the API first)
	streamlit run ui/app.py --server.port $(UI_PORT)

web-install: ## Install the React frontend's pinned dependencies (web/package-lock.json)
	cd web && npm ci

web: ## Run the React frontend on http://localhost:5173 (start the API first)
	cd web && npm run dev

web-test: ## Lint and unit-test the React frontend
	cd web && npm run lint && npm test

web-build: ## Build the React frontend into web/dist (what Vercel/Render serve)
	cd web && npm run build

demo: ## Run the API in the background and the UI in the foreground
	@uvicorn api.main:app --port $(API_PORT) & API_PID=$$!; \
	trap "kill $$API_PID" EXIT INT TERM; \
	streamlit run ui/app.py --server.port $(UI_PORT)

test: ## Unit, API and UI tests (no network, no LLM calls)
	$(PYTHON) -m pytest -q

lint: ## ruff lint and format check
	ruff check .
	ruff format --check .

format: ## Apply ruff fixes and formatting
	ruff check --fix .
	ruff format .

check: lint test ## Everything CI should run

eval-dry: ## Show eval cases, LLM calls and estimated cost (free)
	$(PYTHON) -m tests.eval.run_eval --dry-run --split all $(ARGS)

eval: ## Dev-split eval, hard + grounding metrics only (calls the LLM: costs money)
	$(PYTHON) -m tests.eval.run_eval --no-judge $(ARGS)

eval-full: ## Release eval: all cases, 3 runs, LLM judge (about $9; asks first)
	$(PYTHON) -m tests.eval.run_eval --split all $(ARGS)

try-llm: ## Three sample queries end to end (calls the LLM: a few cents)
	$(PYTHON) scripts/try_llm.py $(ARGS)

clean: ## Remove caches (keeps data and eval results)
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
