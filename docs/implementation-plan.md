# Implementation Plan: AI-Powered Restaurant Recommendation System

This plan breaks the build into phases. It follows the design in [architecture.md](architecture.md) and the requirements in [problemStatement.md](problemStatement.md). Each phase lists its tasks, deliverables and exit criteria. Don't start a phase until the previous phase's exit criteria are met, except where noted under **Parallel work**.

---

## Overview

| Phase | Name | Main output | Depends on | Size |
|-------|------|-------------|------------|------|
| 0 | Project setup ✅ | Repo skeleton, tooling, config | — | S |
| 1 | Data ingestion & preprocessing ✅ | `restaurants.parquet`, `metadata.json` | 0 | M |
| 2 | Data access & candidate retrieval ✅ | `RestaurantRepository`, `CandidateRetriever` | 1 | M |
| 3 | LLM integration (code done; live check waits for credentials) | Prompt builder, LLM client with structured output | 0 (2 for real candidates) | M |
| 4 | Recommendation service ✅ | Orchestrator, validation, fallback, assembler | 2, 3 | M |
| 5 | API layer ✅ (AI explanations wait for credentials) | FastAPI app with `/health`, `/meta`, `/recommendations` | 4 | S |
| 6 | User interface ✅ | Streamlit app | 5 | M |
| 7 | Evaluation & tuning (harness done; paid runs and tuning wait for credentials) | Eval suite; tuned effort level and candidate count | 4 (best after 6) | M |
| 8 | Hardening & handover ✅ (live cache hit waits for credentials) | Caching, logging, docs, run scripts | 5, 6, 7 | S |

Size key: **S** = small, a few focused tasks. **M** = medium, several modules plus tests.

**Parallel work:**
- Phase 3 (prompt and LLM client) can start once Phase 0 is done, using hand-written sample candidates.
- The Phase 6 UI layout can be mocked against a stub API response while Phases 4–5 are in progress.

```
Phase 0 ──► Phase 1 ──► Phase 2 ──┐
   │                              ├──► Phase 4 ──► Phase 5 ──► Phase 6 ──┐
   └──────────► Phase 3 ──────────┘         │                            ├──► Phase 8
                                            └──────► Phase 7 ◄───────────┘
```

---

## Phase 0: Project Setup

**Goal:** a runnable, testable empty project with configuration in place.

**Status:** done, except the first commit and credentials (both need the developer).

### Tasks
- [x] Create the folder layout from [architecture.md §6](architecture.md#6-project-structure): `recommender/`, `recommender/data/`, `recommender/llm/`, `api/`, `ui/`, `tests/`, `tests/eval/`, `data/raw/`, `data/processed/`.
- [x] Add `pyproject.toml` (Python 3.11+) with these dependencies:
  - Runtime: `datasets`, `pandas`, `pyarrow`, `pydantic>=2`, `pydantic-settings`, `anthropic>=2.17`, `fastapi`, `uvicorn`, `streamlit`, `httpx`.
  - Dev: `pytest`, `ruff`. Ruff is limited to Python files, so it doesn't reformat code examples in the `.md` docs.
- [x] Add a `.gitignore` covering the contents of `data/raw/` and `data/processed/` (the folders themselves are kept with `.gitkeep`), `.env`, Python build files, tool caches, `.venv/` and `tests/eval/results/`.
- [x] Add `.env.example` listing every setting from [architecture.md §8](architecture.md#8-configuration): `LLM_MODEL`, `LLM_EFFORT`, `LLM_TIMEOUT_S`, `MAX_CANDIDATES`, `BUDGET_LOW_MAX`, `BUDGET_MEDIUM_MAX`, `CACHE_TTL_S`, and an optional `ANTHROPIC_API_KEY`.
- [x] Implement `recommender/config.py`: a `Settings` class (pydantic-settings) with the defaults from §8 and a cached `get_settings()`. It also:
  - Refuses bad values at startup ([edge-case.md](edge-case.md) CFG-01 to CFG-03).
  - Stores `ANTHROPIC_API_KEY` as a secret that is never printed (CFG-08).
  - Provides `data_dir`, `raw_dir` and `processed_dir` paths.
- [x] Write `tests/test_config.py`: defaults, environment overrides, and each validation rule.
- [ ] Set up LLM credentials: install the `ant` CLI and run `ant auth login`, or put `ANTHROPIC_API_KEY` in `.env`. Needed by Phase 3.
- [ ] Initialize git and make the first commit. The repo is initialized on `main` with all files staged. A git author name and email must be set first.

### Deliverables
- Project skeleton, `pyproject.toml`, `config.py`, `.env.example`, `.gitignore`, `tests/test_config.py`.

### Exit criteria
- `pip install -e ".[dev]"` succeeds.
- `pytest` passes (the config tests).
- `ruff check .` and `ruff format --check .` pass.
- `python -c "from recommender.config import get_settings; print(get_settings())"` prints the defaults.

---

## Phase 1: Data Ingestion & Preprocessing

**Status:** done.

**Goal:** turn the raw Hugging Face dataset into a clean, de-duplicated restaurant table and a metadata file. Covers [architecture.md §4.1](architecture.md#41-data-ingestion--preprocessing-offline) and the problem statement's "Data Ingestion" stage.

### Tasks
- [x] **Explore first.** Load the dataset once in a notebook or script. Confirm the column names, the row count (~51.7k), the distinct `location` values, and examples of dirty values (`rate`, `approx_cost(for two people)`). Note any surprises in `architecture.md`.
- [x] Implement pure cleaning functions in `recommender/data/cleaning.py`:
  - `parse_rate(str) -> float | None`: handles `"4.1/5"`, `"4.1 /5"`, `"NEW"`, `"-"`, blanks.
  - `parse_cost(str) -> int | None`: handles `"800"` and `"1,200"`.
  - `split_list(str) -> list[str]`: for `cuisines`, `dish_liked` and `rest_type`; strips spaces and drops empty and duplicate entries. Not title-cased (that breaks "BBQ"); `canonical_casing()` merges spellings that differ only in case.
  - `fix_text(str)`: repairs the dataset's repeatedly mis-encoded text ("CafÃ\x83Â…" → "Café"), HTML entities and whitespace.
  - `is_new_rating(str)`, `normalize_key(str)`: helpers for the `NEW` flag and for matching names and addresses.
  - `parse_bool(str) -> bool`: `"Yes"` / `"No"`.
  - `extract_review_snippets(str, n=3, max_len=200) -> list[str]`: parses the `reviews_list` string safely with `ast.literal_eval`, with a fallback when parsing fails.
  - `budget_band(cost, low_max, medium_max) -> str`.
  - `make_restaurant_id(name, address) -> str`: a stable short hash such as `r_8f3a1c`.
- [x] Write `tests/test_cleaning.py` covering every function, including edge cases.
- [x] Implement `recommender/data/ingest.py` (CLI: `python -m recommender.data.ingest`):
  1. Load with `datasets.load_dataset(..., split="train")` and convert to pandas.
  2. Select and rename columns.
  3. Apply the cleaning functions.
  4. De-duplicate on `(name, address)`. Merge `listing_type` values into a list and keep the row with the most votes.
  5. Derive `restaurant_id`, `review_snippets` and `is_new`. `budget_band` is worked out at load time instead (Phase 2), so threshold changes need no re-ingest ([edge-case.md](edge-case.md) CFG-04).
  6. Drop `reviews_list`, `menu_item` and `phone`.
  7. Write `data/processed/restaurants.parquet`.
  8. Write `data/processed/metadata.json`: locations, cuisines, `rest_type` values, budget thresholds and a dataset snapshot note.
- [x] Log row counts after each step and the share of nulls in each column. Fail the run if fewer than 5k restaurants are left.

### Deliverables
- `cleaning.py`, `ingest.py`, `test_cleaning.py`.
- `restaurants.parquet` and `metadata.json` (generated, not committed).

### Exit criteria
- All cleaning tests pass. ✅
- The ingest run completes and logs reasonable numbers (roughly 10–13k unique restaurants expected). ✅ 12,445 restaurants, 93 locations, 107 cuisines, in about 8 s.
- Spot-check 10 random rows by hand against the raw data. ✅ 10/10 matched.

### What we learned
- 24% of restaurants are unrated, 63% have no liked dishes, 20% have no usable review snippets.
- Garbled characters affect 269 names and about a third of reviews. Names repair fully; unrepairable stretches in reviews are removed.
- 6-character IDs collided, so IDs are 8 characters (the collision check handles this automatically).
- Locations include region names ("West Bangalore") and comma-containing names ("ITPL Main Road, Whitefield").

---

## Phase 2: Data Access & Candidate Retrieval

**Status:** done.

**Goal:** turn user preferences into a ranked short list of candidates without using the LLM. Covers [architecture.md §4.2–4.4](architecture.md#42-data-access-restaurantrepository) and the problem statement's "User Input" stage and the filtering part of the "Integration Layer".

### Tasks
- [x] Implement the input models in `recommender/models.py`: `Budget` and `UserPreferences`, with the field limits from §4.3.
- [x] Implement `recommender/data/repository.py` (`RestaurantRepository`):
  - Load the Parquet file and the metadata once.
  - `get_locations()`, `get_cuisines()`, `get_rest_types()`, `get_by_ids(ids)`, `dataframe()`.
  - Raise a clear error if the processed files are missing ("run the ingest step first").
- [x] Implement the keyword map for additional preferences in `recommender/retrieval.py`. It turns phrases such as "online order", "table booking", "cafe" and "quick bites" into structured filters. The original free text stays as it is, for the LLM.
- [x] Implement `CandidateRetriever.find(prefs) -> RetrievalResult` (can still be unpacked as `(candidates, relaxations)`):
  - Hard filters: location, budget band, cuisine overlap, minimum rating (excluding unrated restaurants when `min_rating > 0`), structured toggles.
  - Pre-score: `0.6·norm(rating) + 0.3·norm(log1p(votes)) + 0.1·cuisine_match_ratio`.
  - Cut to the top `MAX_CANDIDATES`.
  - Relax filters in order (budget → rating → location, if an adjacency map exists) until at least `top_k` candidates remain. Record each step in `relaxations`, in plain English.
- [x] Write `tests/test_retrieval.py` using a small in-memory fixture DataFrame (about 20 hand-made rows):
  - Each filter on its own, including the edges of the budget bands.
  - Score ordering.
  - Relaxation order and messages.
  - The empty result after all relaxations.

- [x] Also added: `resolve_location()` / `resolve_cuisines()` with suggestions and city-name handling (IN-02 to IN-04, IN-12); `formatting.py` for ₹ amounts in Indian digit grouping; exact matches ranked before relaxed ones (RET-29); the nearby-neighborhood step works when an adjacency map is supplied (none is shipped yet).

### Deliverables
- `models.py` (input models), `repository.py`, `retrieval.py`, `formatting.py`, `tests/conftest.py`, `test_retrieval.py`.

### Exit criteria
- Retrieval tests pass. ✅
- A manual run on real data, e.g. *Indiranagar, medium, Italian, ≥ 4.0*, returns sensible candidates ordered by score in under 100 ms. ✅ 23 candidates, 1–3 ms per query; data loads in 0.06 s.

---

## Phase 3: LLM Integration

**Status:** code and tests done. The live run (`scripts/try_llm.py`) waits for credentials; without them it reports `no_credentials` for each query instead of crashing.

**Goal:** given preferences and candidates, get back a validated, ranked list with explanations. Covers [architecture.md §4.5–4.6](architecture.md#45-prompt-builder) and the problem statement's "Integration Layer" (prompt design) and "Recommendation Engine" stages.

### Tasks
- [x] Implement the output schemas in `recommender/llm/schemas.py`: `RankedPick` and `LLMRecommendation`.
- [x] Implement `recommender/llm/prompt.py`:
  - `SYSTEM_PROMPT`: the fixed text from §4.5, versioned with a `PROMPT_VERSION` constant. It has no per-request values; the number of picks is sent as `pick_count` in the payload.
  - `build_payload(prefs, candidates, relaxations) -> str`: compact JSON with only the needed fields and IDs like `r_xxxxxx`.
  - A unit test that the payload contains every candidate ID and none of the dropped columns.
- [x] Implement `recommender/llm/client.py` (`LLMClient.rank(payload) -> LLMRecommendation`):
  - `anthropic.Anthropic()` client with the timeout from settings.
  - `client.beta.messages.parse(...)` (the beta endpoint is needed for `fallbacks`) with `model=settings.llm_model`, `max_tokens=16000`, the system prompt and `output_format=LLMRecommendation`.
  - Set the effort level explicitly from `LLM_EFFORT` (`output_config.effort`).
  - Enable server-side model fallback for refusals (`fallbacks: "default"` with beta `server-side-fallback-2026-07-01`). Checked against the installed SDK (anthropic 2.17.0).
  - Check `stop_reason`. Raise `LLMUnavailable` on `"refusal"`, on `max_tokens` truncation, or on final API errors after the SDK's built-in retries. Catch specific SDK errors (rate limit, connection, API status), not one broad exception.
  - Log `response.usage`, the model, `PROMPT_VERSION` and the latency.
  - Missing credentials raise `LLMUnavailable("no_credentials")` (LLM-40). Added the `LLM_MAX_RETRIES` setting (default 2) so the worst-case wait can be reduced (LLM-33).
- [x] Write `tests/test_llm.py`: payload contents, null handling, pick count, and every error path, using a fake Anthropic client.
- [x] Write a script `scripts/try_llm.py` that runs 3 sample preference sets end to end (retriever → prompt → LLM) and prints the result. `--dry-run` builds the prompts without calling the API.

### Deliverables
- `schemas.py`, `prompt.py`, `client.py`, `tests/test_llm.py`, `scripts/try_llm.py`.

### Exit criteria
All four need a live run with credentials (`python scripts/try_llm.py`):
- `try_llm.py` returns a valid `LLMRecommendation` for all 3 samples.
- Every returned `restaurant_id` is in the candidate set.
- The explanations cite real facts from the data.
- Token usage per call is logged and roughly matches the estimate in [architecture.md §9](architecture.md#9-non-functional-considerations) (~3–6k input, < 1.5k output). The dry run measured payloads of 13–25k characters.

---

## Phase 4: Recommendation Service

**Status:** done.

**Goal:** one function that turns preferences into the final response, and still returns results when the LLM fails. Covers [architecture.md §4.7–4.8](architecture.md#47-response-assembler).

### Tasks
- [x] Add the output models to `recommender/models.py`: `Recommendation` and `RecommendationResponse`.
- [x] Implement `recommender/service.py`:
  - `validate_picks(llm_result, candidates, top_k)`: drop unknown and duplicate IDs, renumber ranks, and top up from the pre-scored list if picks are short. Mark top-ups `ai_generated=False`.
  - `fallback_picks(candidates, top_k)`: the pre-scored top `k` with a template explanation (e.g. *"Rated 4.3 from 1,520 votes; Italian; ₹1,200 for two"*).
  - `assemble(...)`: join the picks with dataset rows so that name, cuisines, rating, votes, cost, location and `rest_type` always come from the data.
  - `RecommendationService.recommend(prefs)`: the orchestrator from §4.8, including the empty-result path that skips the LLM call.
- [x] Write `tests/test_service.py` with a fake `LLMClient`. Cover:
  - The happy path.
  - Hallucinated IDs dropped.
  - Duplicate IDs dropped.
  - Too few picks, so the list is topped up.
  - `LLMUnavailable`, so the full fallback is used.
  - No candidates, so the LLM is never called.
  - Every displayed fact equals the source row.

- [x] Also added, from [edge-case.md](edge-case.md) (proposed defaults applied):
  - Messy LLM ranks are sorted and renumbered; extra picks are ignored; empty explanations get the template; explanations over 600 characters are cut at a sentence (LLM-12 to LLM-16).
  - The LLM summary is kept only if no pick was dropped and at least one AI pick remains (LLM-20, SVC-01).
  - Only `LLMUnavailable` triggers the fallback; other errors surface as bugs (SVC-07).
  - `llm_status` (`unknown` / `ok` / `degraded` / `misconfigured`) for `/health` (LLM-36).
  - Zomato links lose their long tracking query, and non-Zomato links are dropped (UI-31).
  - Response fields for the UI: `is_new`, `url`, `preference_match`, `message`, `fallback_reason`, `prompt_version`.

### Deliverables
- `service.py`, output models, `test_service.py`.

### Exit criteria
- All service tests pass. ✅
- A manual run with the LLM turned off (e.g. an invalid key) still returns sensible fallback results. ✅ With no credentials, *Indiranagar, medium, Italian, ≥ 4.0* returns Toit, The Pizza Bakery, Chianti, Pasta Street and 1131 Bar + Kitchen with factual template explanations; an empty search skips the LLM.

---

## Phase 5: API Layer

**Status:** done. The API returns real data-based results now; AI-written explanations appear once credentials are set up.

**Goal:** expose the service over HTTP. Covers [architecture.md §4.9](architecture.md#49-api-layer).

### Tasks
- [x] Implement `api/main.py`:
  - Load the repository, retriever, LLM client and service once at startup, in the lifespan handler.
  - `GET /health`: status, and whether the dataset is loaded.
  - `GET /meta`: locations, cuisines, budget bands with ₹ ranges, and the data snapshot note.
  - `POST /recommendations`: body `UserPreferences`, returns `RecommendationResponse`.
  - Validate location and cuisines against the metadata. Return `422` with the valid options when they don't match.
  - Add CORS for the UI's origin.
- [x] Write `tests/test_api.py` using `TestClient`, with the service's LLM client mocked: health, meta, a happy path, and the 422 cases.
- [x] Add a run command: `uvicorn api.main:app --reload`.
- [x] Also added: `X-Request-ID` on every response; generic `500` with the request ID for unexpected errors (API-07); `413` for bodies over 16 KB (API-03); refusal to start without processed data (API-04); `200` with fallback results when the LLM is unavailable (API-05); the slow endpoint runs in a worker thread (API-06); `CORS_ORIGINS` setting (API-08); `422` errors carry suggestions (API-10).

### Deliverables
- `api/main.py`, `test_api.py`.

### Exit criteria
- API tests pass. ✅
- `curl -X POST localhost:8000/recommendations -d '{...}'` returns real recommendations. ✅ for dataset results; the AI-written explanations need credentials (until then `fallback_reason` is `no_credentials` and `/health` shows `llm: misconfigured`).
- The `/docs` page shows all the endpoints. ✅

---

## Phase 6: User Interface

**Status:** done.

**Goal:** a simple UI that collects preferences and shows the results clearly. Covers [architecture.md §4.10](architecture.md#410-ui-output-display) and the problem statement's "Output Display" stage.

### Tasks
- [x] Implement `ui/app.py` (Streamlit):
  - Read the API URL from an environment variable (default `http://localhost:8000`).
  - Call `/meta` once and cache it.
  - **Sidebar form:**
    - Location (searchable select)
    - Budget (radio buttons with the ₹ ranges)
    - Cuisines (multi-select)
    - Minimum rating (slider, 0–5, step 0.5)
    - Additional preferences (text box)
    - Online order and table booking toggles
    - Number of results (1–10)
  - **Results:**
    - A banner listing any relaxations.
    - The AI summary.
    - One card per restaurant: name, cuisine tags, ★ rating and vote count, ₹ cost for two, the explanation, a Zomato link, and an "AI-generated" or "Ranked by rating" label.
  - **States:** a spinner while waiting, a friendly message when there are no results, and an error message when the API can't be reached.
  - A footer noting the data snapshot.
- [x] Manual test pass with the 5 scenarios from the Phase 7 eval cases. Run headless against the live API: common query (5 cards), budget relaxation (banner), few results (2 cards plus "Only 2 match"), empty (tips), and unrated restaurants ("No rating yet").
- [x] Also added, from [edge-case.md §8](edge-case.md#8-user-interface): Retry when the API is down (UI-01); "Taking longer than usual…" after 10 s and a `UI_TIMEOUT_S` above the worst-case LLM wait (UI-02, with a startup warning for CFG-07); button disabled while searching (UI-03); search only on submit (UI-04); `422` suggestions and `500` request IDs (UI-05, UI-06); a note when results are ranked by rating because the AI is unavailable; all text markdown-escaped (UI-30).
- [x] Tests: `tests/test_ui.py`, covering the display helpers, the API client's error handling, and the real page run headless with Streamlit `AppTest` against a fake API.

### Deliverables
- `ui/app.py`, `ui/view.py`, `ui/api_client.py`, `tests/test_ui.py`.

### Exit criteria
- Running `streamlit run ui/app.py` with the API up gives a working form-to-cards flow. ✅ (also `make demo`)
- Every card shows all five fields the problem statement asks for: **name, cuisine, rating, estimated cost and AI explanation**. ✅ Until credentials are set up, the explanation is the factual template, labelled "Ranked by rating".

---

## Phase 7: Evaluation & Tuning

**Status:** the harness is built and tested. The paid runs (baseline, tuning, hand review, judge calibration) need credentials and your go-ahead: a full run with the judge is estimated at about $9.30, and the dev split without the judge at about $3.50 (`make eval-dry`).

**Goal:** measure recommendation quality and tune the settings using evidence. Covers [architecture.md §7](architecture.md#7-quality-testing-and-evaluation). The full eval design (cases, metrics, judge, cost, tuning protocol, release gate) is in [eval.md](eval.md). The tasks below are the minimum; eval.md adds to them.

### Tasks
- [x] Write `tests/eval/cases.yaml` with 20–30 preference sets covering:
  - Common queries (popular neighborhoods and cuisines).
  - Strict queries that trigger relaxation.
  - Queries with no results.
  - Subjective extras ("family-friendly", "romantic", "quick service").
  - Conflicting preferences (e.g. high rating plus a low budget).
- [x] Implement `tests/eval/run_eval.py`. For each case it calls the service and records:
  - Valid-ID rate (target: 100%).
  - Hard-filter compliance of the picks.
  - Fact grounding: each explanation mentions at least one real fact (cuisine, rating or cost) from its restaurant.
  - Fallback rate, latency, and input/output tokens.
  - The results are written to `tests/eval/results/<timestamp>.json`.
- [x] Also built: `checks.py` (H1–H7, G1–G4, case expectations, gate), `judge.py` + `judge_prompt.md` (Q1–Q4), `compare.py` (diff two runs against the noise thresholds), a `_review.md` sheet per run for the hand review, and `tests/test_eval_checks.py` (checks against a recorded fixture and deliberately broken copies, plus the runner end to end with a fake LLM). 26 cases: 18 dev, 8 holdout, verified against the real data with `--dry-run`.
- [x] Harness check without credentials (`--allow-fallback`, free): all deterministic metrics pass (H3–H7, G4, counts, empty path); the gate correctly fails on the 100% fallback rate.
- [ ] Baseline run with credentials (`make eval-full`).
- [ ] Calibrate the judge against 15 hand grades (eval.md §4.3).
- [ ] Review 10 outputs by hand for tone, relevance and how well subjective extras are handled.
- [ ] **Tune** one variable at a time, re-running the eval after each change:
  - `LLM_EFFORT`: compare `low` and `medium`. Keep the cheaper level if quality holds.
  - `MAX_CANDIDATES`: compare 15, 25 and 40.
  - Prompt wording, if the hand review shows problems. Bump `PROMPT_VERSION` with each change.
- [ ] Record the chosen settings and the reasons in `architecture.md §8`.

### Deliverables
- The eval cases, the runner, the results files, and the tuned defaults.

### Exit criteria
All need a live run with credentials:
- Valid-ID rate is 100%.
- Hard-filter compliance is 100%.
- Fact grounding is at least 95%.
- Fallback rate is 0% when the API is healthy.
- Median latency is acceptable for the UI (target: under 10 s).

---

## Phase 8: Hardening & Handover

**Status:** done. The live cache hit waits for credentials, because fallback answers are deliberately not cached; it's covered by tests with a fake LLM.

**Goal:** make the app easy to run, cheap to use repeatedly, and easy for the next person to pick up.

### Tasks
- [x] Add a response cache to the service: an in-memory TTL cache keyed by a hash of the normalized `UserPreferences`, with the TTL from `CACHE_TTL_S`.
- [x] Add structured logging (JSON lines) per request: request ID, candidate count, relaxations, model, prompt version, tokens, latency, fallback used.
- [x] Add a `Makefile` or scripts with these targets:
  - `make ingest`
  - `make api`
  - `make ui`
  - `make test`
  - `make eval`
- [x] Write `README.md`:
  - What the project is and its limits (Bangalore-only snapshot).
  - Setup: install, credentials, ingest.
  - How to run the API and the UI.
  - How to run the tests and the eval.
  - Links to the architecture doc and this plan.
- [x] Run `ruff` and fix any issues. Make sure the whole test suite passes.
- [x] Optional: the devcontainer now installs the project and forwards ports 8000 and 8501. No Dockerfile yet.
- [x] Also added: an LRU limit of `CACHE_MAX_ENTRIES` (CACHE-06); fallback answers not cached, empty results cached (CACHE-03, CACHE-04); `cached` on the response and cache stats on `/health`; free-text preferences logged only as a length; an access log line per HTTP request; caller-supplied `X-Request-ID` values accepted only if short and printable; `make demo`, `make eval-dry`, `make eval-full`, `make try-llm`.

- [x] **Provider-neutral LLM (requested after Phase 8):** `LLM_PROVIDER=anthropic` (default) or `openai_compatible`, which covers OpenAI, Gemini, Mistral, Groq, DeepSeek, OpenRouter, Azure OpenAI, Ollama, vLLM and others. A shared interface (`recommender/llm/base.py`) and factory feed the service, the API, `try_llm.py` and the eval judge. Tested with a mock HTTP server (`tests/test_llm_providers.py`) and end to end through the real API against a local stand-in provider, which also showed a live cache hit.

### Deliverables
- Cache, logging, `Makefile`, `README.md`, provider-neutral LLM layer.

### Exit criteria
- A new developer can go from a fresh clone to a working demo by following only the README. ✅ (install → ingest → `make demo`)
- A repeat query is served from the cache with no LLM call. ✅ in tests; live, once credentials make the answers cacheable.
- All tests and the eval pass. Tests ✅ (307). The eval needs credentials.

---

## Requirement Traceability

| Problem statement requirement | Phase(s) |
|-------------------------------|----------|
| Load and preprocess the Zomato dataset from Hugging Face | 1 |
| Extract name, location, cuisine, cost, rating | 1 |
| Collect location, budget, cuisine, minimum rating, extras | 2 (model), 5 (API), 6 (UI) |
| Filter and prepare relevant restaurant data | 2 |
| Pass structured results into an LLM prompt | 3 |
| Prompt that helps the LLM reason and rank | 3, tuned in 7 |
| LLM ranks restaurants | 3, 4 |
| LLM explains why each fits | 3, 4 |
| LLM summarizes choices (optional) | 3, 4, 6 |
| Display name, cuisine, rating, estimated cost, AI explanation | 4 (data), 6 (display) |

---

## Risks and Mitigations

| Risk | Impact | Mitigation | Phase |
|------|--------|------------|-------|
| The dataset is Bangalore-only, but the problem statement mentions Delhi | Users expect city choice | Make the location input a Bangalore neighborhood; state this in the UI and README; multi-city is a future extension | 1, 6, 8 |
| Dirty or unexpected values in the raw data | Crashes or wrong filters | Pure, tested cleaning functions; null-rate logging; spot checks | 1 |
| Strict filters return too few restaurants | Empty or poor results | Relax filters in a fixed order, and tell the user | 2 |
| The LLM picks restaurants that aren't in the candidate list, or invents facts | Wrong information shown | Structured output; ID validation; display facts only from the dataset; grounding check in the eval | 3, 4, 7 |
| LLM outage, refusal or rate limit | No results | SDK retries, server-side fallback, then a deterministic fallback | 3, 4 |
| Latency or cost higher than expected | Slow UI, high cost | Cap the candidate count, tune the effort level using the eval, cache repeat queries | 7, 8 |
| Subjective extras ("family-friendly") can't be verified | Weak explanations | Send review snippets and `dish_liked`; the prompt tells the LLM to say when it can't verify a preference | 1, 3 |

---

## Definition of Done (project)

- [ ] All phases' exit criteria are met.
- [ ] Every requirement in [problemStatement.md](problemStatement.md) maps to working functionality (see the traceability table).
- [ ] Unit, API and eval suites pass. Eval targets from Phase 7 are met.
- [ ] The README lets a new developer run the full demo.
- [ ] [architecture.md](architecture.md) is updated with any design changes made during the build.
