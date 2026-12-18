# Restaurant Recommendations for Bangalore (Zomato + Claude)

Tell it where you are, what you want to spend and what you feel like eating. It filters
the public Zomato Bangalore dataset for matching restaurants, then Claude ranks the best
matches and explains each pick in plain English. Claude is the default model; any
provider with an OpenAI-compatible API can be used instead. Every fact on a result card (name,
cuisines, rating, cost) comes from the dataset; Claude only chooses, orders and explains.

```
Streamlit UI ──HTTP──► FastAPI ──► RecommendationService
                                     ├─ CandidateRetriever (pandas filters, relaxation)
                                     ├─ LLM (rank + explain, structured output):
                                     │    Claude, or any OpenAI-compatible provider
                                     └─ fallback: rank by rating when Claude is unavailable
```

**Limits.** The data is a one-off 2019 snapshot of Zomato **Bangalore** (12,445
restaurants in 93 neighborhoods), so ratings, prices and availability may have changed,
and other cities aren't covered. Free-text preferences like "romantic" can only be judged
from review snippets and liked dishes.

Design: [architecture.md](docs/architecture.md) · Build plan: [implementation-plan.md](docs/implementation-plan.md) ·
Edge cases: [edge-case.md](docs/edge-case.md) · Evaluation: [eval.md](docs/eval.md)

---

## Setup

Needs Python 3.11+. In the devcontainer, the install step runs automatically.

```bash
make install    # pip install -e ".[dev]"
```

The processed dataset (`data/processed/`) is committed, so there's nothing to download.
To rebuild it from the source dataset, run `make ingest` (about 1 minute), then commit
`restaurants.parquet` and `metadata.json` together.

The API's runtime dependencies are pinned in `requirements.txt` (used by the
[Dockerfile](Dockerfile)). After changing `dependencies` in `pyproject.toml`, run
`make lock`. Deployment: [deployment-plan.md](docs/deployment-plan.md).

**LLM credentials** (for AI explanations). Copy `.env.example` to `.env`, then either:

- **Claude (default):** run `ant auth login` (browser sign-in with a Claude Console
  account, no key to copy), or set `ANTHROPIC_API_KEY=` in `.env`.
- **Any other provider** with an OpenAI-compatible API (OpenAI, Gemini, Mistral, Groq,
  DeepSeek, OpenRouter, Azure OpenAI, Ollama, vLLM, …):
  ```
  LLM_PROVIDER=openai_compatible
  LLM_BASE_URL=https://api.openai.com/v1     # the provider's OpenAI-compatible URL
  LLM_MODEL=<provider's model id>
  LLM_API_KEY=<your key>                     # omit for a local server
  ```
  `.env.example` lists base URLs for common providers. If a provider rejects JSON-schema
  output, set `LLM_JSON_MODE=json_object`.

Keep keys in `.env` (git-ignored), not in your shell profile. Without credentials the app
still works: results are ranked by rating and votes, with short factual explanations, and
the UI says so. The prompt and eval targets were designed with Claude; after switching
provider, run the eval (`make eval`) to check quality.

Settings are optional. Copy `.env.example` to `.env` to change them; each is described
there and in [architecture.md §8](docs/architecture.md#8-configuration).

## Run

```bash
make demo       # API on :8000 and UI on :8501 together
```

Or in two terminals: `make api`, then `make ui`. Open http://localhost:8501.
The API docs are at http://localhost:8000/docs.

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | Dataset loaded, LLM status (`unknown` / `ok` / `degraded` / `misconfigured`), cache stats |
| `GET /meta` | Neighborhoods, cuisines, budget bands with ₹ ranges, input limits |
| `POST /recommendations` | Preferences in, ranked and explained results out |

```bash
curl -s localhost:8000/recommendations -H 'Content-Type: application/json' \
  -d '{"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"], "min_rating": 4.0}'
```

Unknown neighborhoods or cuisines return `422` with suggestions. A repeat of a recent query
is served from an in-memory cache (`"cached": true`) with no new LLM call. Logs are JSON
lines, one per request, with tokens, latency and any fallback reason (`LOG_FORMAT=text` for
plain text).

## Test

```bash
make test       # unit, API and UI tests: fake LLM, no network, about 2 s
make lint       # ruff
make try-llm    # 3 real queries end to end (needs credentials; a few cents)
```

## Evaluate

The eval runs real queries through the real model and scores the results: valid picks,
filter compliance, facts grounded in the data, injection resistance, latency and cost.
See [eval.md](docs/eval.md).

```bash
make eval-dry                       # cases, number of calls, estimated cost: free
make eval                           # dev cases, no judge (about $3)
make eval-full                      # release gate: all cases, 3 runs, LLM judge (about $9 on Claude Opus 5.5)
make eval ARGS="--prices 2.5,10"    # cost figures for another model ($ per million in, out)
make eval ARGS="--tags security --runs 1"
python -m tests.eval.compare tests/eval/results/A.json tests/eval/results/B.json
```

Paid runs print the estimate and ask before starting. Results go to `tests/eval/results/`
(not committed), with a `_review.md` sheet of outputs to grade by hand.

## Project layout

```
recommender/          core library
  data/               cleaning, ingest (offline), repository (loaded once)
  llm/                prompt, schemas, provider clients (Anthropic, OpenAI-compatible), factory
  retrieval.py        filters, pre-score, relaxation
  service.py          orchestrator: retrieve → LLM → validate → assemble; cache; request log
api/main.py           FastAPI app
ui/                   Streamlit app (app.py), display helpers (view.py), API client
tests/                pytest suite; tests/eval/ holds the eval cases, checks, judge, runner
scripts/try_llm.py    manual end-to-end check
docs/                 problem statement, architecture, implementation plan, edge cases, eval design
```
