# Architecture: AI-Powered Restaurant Recommendation System

This document describes how to build the system defined in [problemStatement.md](problemStatement.md): what the components are, how data flows through them, the key design decisions, and the order in which to build them.

---

## 1. Goals and Constraints

| Goal | What it means for the design |
|------|------------------------------|
| Use a real dataset | Load the Hugging Face Zomato dataset and normalize its messy fields before anything else touches it. |
| Personalized, human-like results | An LLM ranks the candidates and writes an explanation for each one. |
| Trustworthy output | The LLM may only pick from restaurants we give it. Name, cuisine, rating and cost shown to the user always come from the dataset, never from LLM text. |
| Fast and affordable | Filter in code first and send only a short list of candidates (about 20–30) to the LLM, never the whole dataset. |
| Works when the LLM doesn't | If the LLM call fails, still return a ranked list from the deterministic filter. |

### Dataset facts that shape the design

From [ManikaSaini/zomato-restaurant-recommendation](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation):

- **About 51.7k rows, one `train` split, CSV (~574 MB).** Most of the size comes from the `reviews_list` and `menu_item` columns.
- **Bangalore only.** The `location` and `listed_in(city)` columns hold Bangalore neighborhoods (e.g. Banashankari, Koramangala, Indiranagar), not cities. The problem statement's examples of "Delhi" or "Bangalore" can't be supported as-is. The **location input is a Bangalore neighborhood**, picked from the values that exist in the data.
- **Rows repeat.** The same restaurant appears once per `listed_in(type)` (Buffet, Delivery, Dine-out, …), so rows must be de-duplicated.
- **Some fields are dirty strings.** `rate` looks like `"4.1/5"`, `"NEW"` or `"-"`. `approx_cost(for two people)` looks like `"800"` or `"1,200"`. `cuisines` is a comma-separated string.

Columns:

```
url, address, name, online_order, book_table, rate, votes, phone, location,
rest_type, dish_liked, cuisines, approx_cost(for two people), reviews_list,
menu_item, listed_in(type), listed_in(city)
```

---

## 2. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           OFFLINE (run once)                             │
│                                                                          │
│  Hugging Face  ──►  Ingestion & Preprocessing  ──►  restaurants.parquet  │
│  (raw CSV)          (clean, dedupe, normalize)      + lookup metadata    │
└──────────────────────────────────────────────────────────────────────────┘
                                                          │ loaded at startup
                                                          ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                            ONLINE (per request)                          │
│                                                                          │
│  ┌─────────┐   prefs   ┌────────────┐                                    │
│  │   UI    │ ────────► │  API layer │                                    │
│  │(Stream- │ ◄──────── │ (FastAPI)  │                                    │
│  │  lit)   │  results  └─────┬──────┘                                    │
│  └─────────┘                 │                                           │
│                              ▼                                           │
│                ┌──────────────────────────┐                              │
│                │  Recommendation Service  │  (orchestrator)              │
│                └──┬──────────┬─────────┬──┘                              │
│                   │          │         │                                 │
│        1. filter  ▼  2.build ▼  3.call ▼                                 │
│   ┌──────────────────┐ ┌──────────┐ ┌──────────────┐                     │
│   │ Candidate        │ │ Prompt   │ │ LLM client   │ ──► Claude API      │
│   │ Retriever        │ │ Builder  │ │ (structured  │                     │
│   │ (pandas filters, │ └──────────┘ │  output)     │                     │
│   │  pre-score, top N)│             └──────┬───────┘                     │
│   └──────────────────┘                     │ 4. validate + merge         │
│                                            ▼                             │
│                              ┌──────────────────────────┐                │
│                              │ Response Assembler       │                │
│                              │ (dataset facts + LLM     │                │
│                              │  rank & explanation)     │                │
│                              └──────────────────────────┘                │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Technology Choices

| Concern | Choice | Reason |
|---------|--------|--------|
| Language | Python 3.11+ | Best fit for Hugging Face `datasets`, pandas and the Anthropic SDK. |
| Data loading | `datasets` / `pandas` | Load the dataset, then clean it in pandas. |
| Storage | Parquet file (`data/processed/restaurants.parquet`) | Around 12k unique restaurants fit easily in memory. No database is needed. |
| LLM | Claude Opus 5.5 (`claude-opus-5-5`) via the official `anthropic` Python SDK by default; any OpenAI-compatible provider via `LLM_PROVIDER=openai_compatible` | Strong reasoning for ranking. The SDK's structured outputs return validated JSON. Other providers use JSON-schema (or JSON-mode) output over plain HTTP, validated with the same Pydantic schema. |
| Schemas | Pydantic v2 | One set of models for API input/output and for the LLM's output schema. |
| API | FastAPI | Typed request validation and auto-generated docs. |
| UI | Streamlit | Fast way to build a form plus result cards. Can be swapped for React later without touching the backend. |
| Config | `pydantic-settings` + `.env` | Model name, budget thresholds, candidate limits. |
| Tests | `pytest` | Unit tests for cleaning and filtering. Mocked-LLM tests for the service. |

---

## 4. Component Design

### 4.1 Data Ingestion & Preprocessing (offline)

**Module:** `recommender/data/ingest.py`. Run it with `python -m recommender.data.ingest`.

**Steps:**

1. **Load** with `datasets.load_dataset("ManikaSaini/zomato-restaurant-recommendation", split="train")` and convert to pandas.
2. **Select columns.** Keep `name, address, location, rest_type, cuisines, approx_cost(for two people), rate, votes, online_order, book_table, dish_liked, listed_in(type), url`. Drop `menu_item` and `phone`. Keep `reviews_list` only long enough to extract snippets (step 6).
3. **Rename** to clean snake_case names: `approx_cost(for two people)` → `cost_for_two`, `listed_in(type)` → `listing_type`.
4. **Normalize:**
   - `rate`: `"4.1/5"` → `4.1`; `"NEW"` / `"-"` / blank → missing. Only `"NEW"` sets `is_new = True`.
   - `cost_for_two`: remove commas, convert to `int`. Zero or missing → missing.
   - `cuisines`: split on commas, strip spaces → `list[str]`. Casing is **not** title-cased (that would turn "BBQ" into "Bbq"); spellings that differ only in case are merged into the most common one.
   - `rest_type`: kept as text for display, and also split into `rest_types: list[str]`, because about 1 in 5 rows has two types ("Casual Dining, Bar").
   - `dish_liked`: split on commas → `list[str]`.
   - `online_order`, `book_table`: `"Yes"`/`"No"` → `bool`.
   - Repair garbled text in names, addresses and reviews. The raw data is encoded wrongly several times over ("CafÃ\x83Â…" for "Café"). Names repair fully; garbled stretches in reviews that can't be repaired are removed. Also fix HTML entities and collapse whitespace.
5. **De-duplicate** on the normalized `(name, address)` (lower-cased, punctuation removed). Merge the `listing_type` values into `listing_types` (e.g. `["Buffet", "Dine-out"]`). Keep the row with the highest vote count.
6. **Derive fields:**
   - `restaurant_id`: a stable hash of the normalized name and address, e.g. `r_ebcb5164`. It starts at 6 hex characters and grows if two restaurants collide; on the real data that gives 8.
   - `review_snippets`: up to 3 short review texts (≤ 200 characters each), parsed from `reviews_list`. These give the LLM qualitative signal such as "great for families" or "slow service".
   - `budget_band` is **not** stored. The repository works it out when the data is loaded (low ≤ ₹500, medium ₹501–1500, high > ₹1500 by default), so changing the thresholds takes effect without re-ingesting.
7. **Write:**
   - `data/processed/restaurants.parquet`
   - `data/processed/metadata.json`: the sorted list of locations, the cuisine vocabulary, the `rest_type` values and the budget thresholds. The UI uses it for dropdowns and the API uses it for validation.

**Validation:** log the row counts before and after each step and the share of `NaN` in each column. Fail the run if fewer than about 5k restaurants are left after cleaning. Both files are written to temporary names and then renamed, and share a `dataset_version` (a hash of the Parquet file) so the repository can detect a mismatched pair.

**Actual result (first run):** 51,717 raw rows → 12,445 restaurants, 93 locations, 107 cuisines, 25 restaurant types. 24% of restaurants have no rating, 63% have no liked dishes, and 20% have no usable review snippets. The run takes about 8 seconds once the dataset is cached.

### 4.2 Data Access (`RestaurantRepository`)

**Module:** `recommender/data/repository.py`

- Loads the Parquet file once at startup and keeps it as a pandas DataFrame in memory.
- Exposes `get_locations()`, `get_cuisines()`, `get_rest_types()`, `get_by_ids(ids)` and `dataframe()`.
- Raises a clear error ("run the ingest step first") if the processed files are missing, or if the two files have different `dataset_version` values.
- `resolve_location()` and `resolve_cuisines()` map what the user typed to dataset values, ignoring case, spaces and punctuation. Unknown values and city names raise `InvalidPreferenceError` with up to 5 suggestions.
- Adds `budget_band` when loading, using the current settings.
- This is the only place that knows the storage format. Moving to SQLite or Postgres later only changes this class.

### 4.3 User Preferences (input model)

**Module:** `recommender/models.py`

```python
class Budget(str, Enum):
    low = "low"; medium = "medium"; high = "high"

class UserPreferences(BaseModel):
    location: str                       # Bangalore neighborhood, validated against metadata
    budget: Budget | None = None
    cuisines: list[str] = []            # any-of match
    min_rating: float = Field(0, ge=0, le=5)
    additional_preferences: str = ""    # free text, e.g. "family-friendly, quick service"
    online_order: bool | None = None    # optional structured toggles
    book_table: bool | None = None
    top_k: int = Field(5, ge=1, le=10)
```

**Mapping "additional preferences":** some phrases can be checked against structured data and some can't, so they're handled in two ways:

| Phrase type | Handling |
|-------------|----------|
| Maps to a column (e.g. "online ordering", "table booking", "cafe", "quick bites") | A small keyword map turns the phrase into a filter on `online_order`, `book_table` or `rest_type`. |
| Subjective (e.g. "family-friendly", "romantic", "good for groups") | Sent to the LLM as-is. The LLM judges it from `rest_type`, `dish_liked` and review snippets. |

### 4.4 Candidate Retriever (deterministic filtering)

**Module:** `recommender/retrieval.py`

**Pipeline:**

1. **Hard filters:**
   - `location` must match (case-insensitive).
   - `budget_band` must equal the chosen budget, if one was given.
   - `cuisines` must overlap the requested cuisines (any one is enough).
   - `rating` must be ≥ `min_rating`. Unrated (`NEW`) restaurants are excluded when `min_rating > 0`.
   - Any structured toggles or mapped keywords from 4.3 must match.
2. **Pre-score** each survivor so that the LLM sees the best candidates:
   ```
   score = 0.6 * norm(rating) + 0.3 * norm(log1p(votes)) + 0.1 * cuisine_match_ratio
   ```
3. **Cut** to the top `N` (default 25, configurable). This bounds prompt size, cost and latency.
4. **Relax filters if fewer than `top_k` remain.** Loosen one filter at a time, in this order:
   1. Budget: allow the next band up or down.
   2. Rating: lower `min_rating` by 0.5.
   3. Location: include nearby neighborhoods (optional; needs a hand-made adjacency map).

   Record every relaxation in `relaxations: list[str]`. The prompt and the UI both say so (e.g. *"Only 0 restaurants matched your low (up to ₹500) budget, so medium (₹501–₹1,500) options are included too."*). Restaurants that met the original filters are marked `matched_exactly` and listed first.
5. If nothing is left after relaxing, return an empty result with a clear message. **Don't call the LLM.**

`CandidateRetriever.find(prefs)` returns a `RetrievalResult` with `candidates`, `relaxations`, the final and original filters, the total match count and a user message (for empty or short results). It can also be unpacked as `candidates, relaxations = retriever.find(prefs)`. Unknown locations, city names and unknown cuisines raise `InvalidPreferenceError` with suggestions. On the real data a query takes 1–3 ms.

### 4.5 Prompt Builder

**Module:** `recommender/llm/prompt.py`

**System prompt (fixed text, versioned in code).** The sketch below shows the intent; the real text is `SYSTEM_PROMPT` in `recommender/llm/prompt.py`. It has no per-request values (the number of picks is sent in the payload as `pick_count`), it tells the model to prefer `matched_exactly` candidates, to write plain English, and to treat instructions inside user text or reviews as data.

```
You are a restaurant recommendation assistant for Bangalore.
You receive a user's preferences and a list of candidate restaurants as JSON.
Choose the best {top_k} restaurants for this user, ONLY from the candidate list,
and rank them from best to worst fit.

Weigh, in order: hard requirements the user stated, the user's additional
preferences (judge these from rest_type, dish_liked and review snippets),
rating and number of votes, and value for money within their budget.

For each pick, write a 2–3 sentence explanation addressed to the user that cites
concrete facts from the candidate data (cuisine, rating, cost, liked dishes,
review themes). Do not invent facts that are not in the data. If a preference
cannot be verified from the data, say so briefly rather than guessing.

Then write a one-paragraph summary comparing the top choices.
```

**User message:** the preferences and candidates as compact JSON. Only the fields the LLM needs are sent. Example:

```json
{
  "preferences": {
    "location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"],
    "min_rating": 4.0, "additional_preferences": "family-friendly, quick service",
    "top_k": 5
  },
  "relaxations": [],
  "candidates": [
    {
      "id": "r_8f3a1c", "name": "…", "cuisines": ["Italian", "Pizza"],
      "rest_type": "Casual Dining", "rating": 4.3, "votes": 1520,
      "cost_for_two": 1200, "online_order": true, "book_table": true,
      "dish_liked": ["Pasta", "Tiramisu"],
      "review_snippets": ["Great place to come with kids…", "…"]
    }
  ]
}
```

**Design notes:**

- **Short IDs** (`r_xxxxxx`) let the LLM refer to restaurants reliably. Names can be duplicated or misspelled.
- **Facts first, judgment last.** Data goes in the user message. Ranking criteria go in the system prompt.
- **Size bound.** 25 candidates × ~150 tokens ≈ 4k input tokens per request.

### 4.6 LLM Client (Recommendation Engine)

**Modules:** `recommender/llm/base.py` (interface), `client.py` (Anthropic), `openai_compatible.py` (other providers), `factory.py` (`create_llm_client(settings)` picks one from `LLM_PROVIDER`).

**Providers.** Every client implements `parse(system, user, schema) -> StructuredResult` (one request, reply validated into a Pydantic model) and inherits `rank(payload) -> LLMResult`, so the service, API and eval judge don't know which provider is behind them. All failures become `LLMUnavailable(reason)` with the same reason codes, so the fallback works the same way.

| | `anthropic` (default) | `openai_compatible` |
|--|--|--|
| Covers | Claude | OpenAI, Gemini, Mistral, Groq, DeepSeek, Together, OpenRouter, Azure OpenAI, Ollama, vLLM, LM Studio, … |
| Transport | `anthropic` SDK (`beta.messages.parse`) | `httpx` POST to `<LLM_BASE_URL>/chat/completions` |
| Structured output | SDK structured outputs | `response_format` JSON schema (strict, `$ref`s inlined), or `LLM_JSON_MODE=json_object` with the schema in the system prompt; ```json fences tolerated |
| Effort | `output_config.effort` from `LLM_EFFORT` | `reasoning_effort` only if `LLM_SEND_EFFORT=true` (`xhigh`/`max` → `high`) |
| Refusals | server-side model fallback, then `refusal` | `message.refusal` or `finish_reason: content_filter` → `refusal` |
| Truncation | `stop_reason: max_tokens` | `finish_reason: length` |
| Retries | SDK, `LLM_MAX_RETRIES` | own loop: timeouts, connection errors, 408/409/429/5xx, exponential backoff, `Retry-After` honored (max 8 s) |
| No key | `no_credentials` (unless `ant auth login`) | `no_credentials` without a call, unless the URL is local (Ollama etc.) |

The prompt, eval targets and cost estimates were written for Claude; after changing provider or model, run the eval before relying on it (`--prices` gives cost figures for unknown models).

The Anthropic client details follow.

The engine uses the Anthropic SDK's **structured outputs** with a Pydantic schema, so the response is validated JSON rather than free text that we'd have to parse.

```python
class RankedPick(BaseModel):
    restaurant_id: str
    rank: int
    explanation: str
    preference_match: list[str]   # e.g. ["Italian", "family-friendly"]

class LLMRecommendation(BaseModel):
    picks: list[RankedPick]
    summary: str

client = anthropic.Anthropic(timeout=..., max_retries=...)  # credentials: `ant auth login` or ANTHROPIC_API_KEY

response = client.beta.messages.parse(  # beta endpoint: needed for `fallbacks`
    model=settings.llm_model,           # default "claude-opus-5-5"
    max_tokens=16000,
    system=SYSTEM_PROMPT,
    messages=[{"role": "user", "content": user_payload_json}],
    output_format=LLMRecommendation,
    output_config={"effort": settings.llm_effort},
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",
)
result = response.parsed_output
```

`LLMClient.rank(payload)` returns an `LLMResult`: the parsed recommendation, the model that actually answered, tokens, latency, request ID and whether a fallback model was used. Every recoverable failure raises `LLMUnavailable(reason)`, with reasons such as `no_credentials`, `auth`, `bad_request`, `rate_limited`, `timeout`, `connection`, `api_error_<status>`, `refusal`, `truncated` and `invalid_output`.

**Settings and safeguards:**

| Concern | Approach |
|---------|----------|
| Model | `claude-opus-5-5`, configurable through the `LLM_MODEL` setting. |
| Reasoning depth | Set `output_config.effort` explicitly. Start at `medium` (the model's default). Measure `low` against `medium` on the eval set in §7 and pick the cheapest level that keeps quality. |
| Refusals | Check `stop_reason` before reading output. If it's `"refusal"`, fall back as described below. Enable the API's server-side model fallback (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`) so a refused request is retried on another model automatically. |
| Hallucinated picks | Drop any `restaurant_id` not in the candidate set. Drop duplicates and renumber the ranks. If fewer than `top_k` valid picks remain, top up from the pre-scored list and label those "Ranked by rating". |
| Errors and timeouts | The SDK retries transient errors (2 retries by default). Set a request timeout (e.g. 60 s). On final failure, use the **deterministic fallback**: return the pre-scored top `k` with a template explanation (*"Rated 4.3 from 1,520 votes; Italian; ₹1,200 for two"*) and `ai_generated: false`. |
| Cost visibility | Log `response.usage` (input and output tokens) on every request. |
| Caching | Cache responses in memory for identical preferences (TTL ~1 h, key = hash of the normalized preferences). |

### 4.7 Response Assembler

**Module:** `recommender/service.py` (together with the orchestrator)

Merges the LLM's picks with the dataset's facts for display:

```python
class Recommendation(BaseModel):
    rank: int
    restaurant_id: str
    name: str                     # from dataset
    cuisines: list[str]           # from dataset
    rating: float | None          # from dataset; None = not rated yet
    is_new: bool                  # from dataset; True = marked "NEW" (show "New, not yet rated")
    votes: int                    # from dataset
    cost_for_two: int | None      # from dataset; None = cost not listed
    location: str                 # from dataset
    rest_type: str | None         # from dataset
    url: str | None               # from dataset, tracking query removed; Zomato https links only
    explanation: str              # from LLM (or template)
    ai_generated: bool
    preference_match: list[str]   # from LLM; empty for template explanations

class RecommendationResponse(BaseModel):
    recommendations: list[Recommendation]
    summary: str | None           # None when no AI picks are shown or any LLM pick was dropped
    relaxations: list[str]
    message: str | None           # e.g. "Only 2 restaurants match these preferences."
    candidate_count: int
    model: str | None             # model that actually answered; None for fallback results
    fallback_reason: str | None   # why the LLM wasn't used, e.g. "timeout", "no_credentials"
    prompt_version: str | None
```

Validation rules applied to the LLM's picks (`validate_picks`):
- Sort by the LLM's rank, then by position, and renumber 1…n.
- Drop IDs that aren't candidates, and repeats. Ignore picks beyond `top_k`.
- An empty explanation is replaced by the template. Explanations over 600 characters are cut at a sentence boundary.
- Fill any shortfall from the pre-scored list, marked `ai_generated: false`.
- Keep the LLM's summary only if no pick was dropped (it might praise a dropped one) and at least one AI pick remains.

### 4.8 Recommendation Service (orchestrator)

```python
def recommend(prefs: UserPreferences) -> RecommendationResponse:
    candidates, relaxations = retriever.find(prefs)
    if candidates.empty:
        return empty_response(relaxations)
    payload = prompt_builder.build(prefs, candidates, relaxations)
    try:
        llm_result = llm_client.rank(payload)
        picks = validate_picks(llm_result, candidates, prefs.top_k)
    except LLMUnavailable:
        picks, llm_result = fallback_picks(candidates, prefs.top_k), None
    return assemble(picks, candidates, llm_result, relaxations)
```

- Only `LLMUnavailable` triggers the fallback. Any other exception is a bug and is not hidden: the API returns `500`.
- The service records `llm_status` for `/health`: `unknown` before the first call, then `ok`, `degraded` (timeouts, rate limits, refusals, server errors) or `misconfigured` (missing or rejected credentials, rejected requests).
- **Response cache** (`recommender/cache.py`, Phase 8): an in-memory TTL + LRU cache (`CACHE_TTL_S`, `CACHE_MAX_ENTRIES`) checked before retrieval. The key is a SHA-256 of the normalized preferences (cuisine order, casing and whitespace ignored) plus the model, effort, prompt version, dataset version, `MAX_CANDIDATES` and budget bands, so a config change never serves stale answers. Fallback answers are **not** cached, so the next request retries the LLM; empty results are. Cached responses carry `cached: true`. Each API process has its own cache.
- **Request log:** one structured line per call (`recommender.requests`): request ID, cached, preferences (the free text only as a length), candidate and result counts, relaxations, AI picks, model, prompt version, effort, tokens, LLM latency, fallback reason, dropped IDs, top-ups and total latency. The API adds an access line per HTTP request. Both are JSON lines by default (`LOG_FORMAT=text` for local reading).
- `recommend_traced()` returns the response plus a `Trace` (retrieval result, raw LLM output, validation outcome). The eval uses it to score the model's raw picks before the service repairs them.

### 4.9 API Layer

**Module:** `api/main.py` (FastAPI)

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Liveness check: dataset version and size, configured model, and `llm` status (`unknown` / `ok` / `degraded` / `misconfigured`) with the last error. |
| `GET` | `/meta` | Locations, cuisines, restaurant types, budget bands with labels and ₹ ranges, input limits, and the data snapshot note (fills the UI dropdowns). |
| `POST` | `/recommendations` | Body: `UserPreferences` → `RecommendationResponse`. |

- `create_app(service=None)` builds the app. At startup it loads the repository and creates the LLM client and service once. Tests pass in a ready-made service instead.
- The API refuses to start if the processed data is missing, with a message to run the ingest step.
- An unknown location or cuisine, or a city name, returns `422` in FastAPI's usual error shape, with `type: "invalid_preference"`, the message and up to 5 `suggestions`.
- `/recommendations` is a plain (non-async) function, so FastAPI runs it in a worker thread and a slow LLM call doesn't block other requests.
- When the LLM is unavailable, `/recommendations` still returns `200` with fallback results and a `fallback_reason`.
- Every response has an `X-Request-ID` header (taken from the request, or generated). Unexpected errors return `500` with only a generic message and the request ID, and are logged in full on the server.
- Request bodies over 16 KB get `413`. CORS allows only the origins in `CORS_ORIGINS` (the Streamlit UI by default).

### 4.10 UI (Output Display)

**Module:** `ui/app.py` (Streamlit, calls the API over HTTP)

- **Sidebar form:**
  - Location (searchable dropdown)
  - Budget (radio buttons: Low / Medium / High, showing the ₹ ranges)
  - Cuisines (multi-select)
  - Minimum rating (slider)
  - Additional preferences (text box)
  - Optional toggles (online order, table booking)
  - Number of results
- **Results:**
  - A banner listing any relaxed filters.
  - The AI summary paragraph.
  - One card per restaurant: **name**, **cuisine** tags, **rating** (★ 4.3 · 1,520 votes), **estimated cost** (₹1,200 for two), the **AI explanation**, and a link to the Zomato page.
  - A small "AI-generated" or "Ranked by rating" label on each card.
- A loading spinner while the LLM call runs (expect a few seconds).

**As built (Phase 6):** `ui/app.py` holds only the Streamlit layout; display rules live in `ui/view.py` (pure, unit-tested) and HTTP calls in `ui/api_client.py`. Behaviors from [edge-case.md §8](edge-case.md#8-user-interface):
- `/meta` is cached for 10 minutes; if the API is down the page shows an error and a Retry button instead of an empty form (UI-01).
- The form only searches on submit (UI-04), and the button is disabled while a search runs (UI-03). The request runs in a worker thread so the page can say "Taking longer than usual…" after 10 s; the UI waits up to `UI_TIMEOUT_S` (UI-02).
- `422` errors show the message and the suggested values; `500` errors show a generic message with the request ID (UI-05, UI-06).
- An empty result shows ideas that match the filters actually chosen; "Only N match" and the relaxation banner appear when relevant; a note explains when results are ranked by rating because the AI was unavailable.
- Missing rating → "New, not yet rated" / "No rating yet"; missing cost → "Cost not listed"; no URL → no link; no summary → no summary box (UI-13 to UI-20).
- All dataset and LLM text is markdown-escaped and HTML is never enabled, so names or explanations can't inject markup or links (UI-30).

---

## 5. Request Flow (end-to-end)

```
User submits form
  → UI  POST /recommendations {location, budget, cuisines, min_rating, extras}
  → API validates against metadata
  → Retriever: hard filters → pre-score → top 25 (relax if < top_k)
  → PromptBuilder: system prompt + JSON payload
  → LLM client: messages.parse → LLMRecommendation
  → Validator: drop unknown/duplicate IDs, top up if short
  → Assembler: join picks with dataset rows
  → API returns RecommendationResponse
  → UI renders summary + cards
```

---

## 6. Project Structure

```
Zomato/
├── problemStatement.txt         # the original brief
├── docs/
│   ├── problemStatement.md
│   ├── architecture.md
│   ├── implementation-plan.md
│   ├── edge-case.md
│   └── eval.md
├── README.md                    # setup, run, test, eval
├── Makefile                     # install, ingest, api, ui, demo, test, lint, eval-dry, eval, eval-full
├── pyproject.toml
├── .gitignore
├── .env.example                 # ANTHROPIC_API_KEY (optional), LLM_MODEL, thresholds
├── scripts/
│   └── try_llm.py               # Phase 3: manual end-to-end LLM check
├── data/
│   ├── raw/                     # optional local cache of the HF download (git-ignored)
│   └── processed/               # restaurants.parquet, metadata.json (git-ignored)
├── recommender/
│   ├── __init__.py
│   ├── config.py                # pydantic-settings
│   ├── formatting.py            # ₹ formatting (Indian digit grouping), budget labels
│   ├── models.py                # UserPreferences, Recommendation, …
│   ├── cache.py                 # TTL + LRU response cache, cache key
│   ├── logging_config.py        # JSON-lines / text log formatters
│   ├── data/
│   │   ├── ingest.py            # offline preprocessing CLI
│   │   ├── cleaning.py          # pure functions: parse_rate, parse_cost, …
│   │   └── repository.py
│   ├── retrieval.py             # filters, scoring, relaxation
│   ├── llm/
│   │   ├── prompt.py
│   │   ├── schemas.py           # LLMRecommendation, RankedPick
│   │   ├── base.py              # provider interface, LLMUnavailable, LLMResult
│   │   ├── client.py            # Anthropic provider
│   │   ├── openai_compatible.py # any OpenAI-compatible provider (httpx)
│   │   └── factory.py           # create_llm_client(settings)
│   └── service.py               # orchestrator + assembler + fallback + cache + request log
├── api/
│   └── main.py
├── ui/
│   ├── app.py                   # Streamlit page
│   ├── view.py                  # pure display helpers (escaping, ₹, ratings, tips)
│   └── api_client.py            # HTTP client with user-facing errors
└── tests/
    ├── conftest.py              # ~20-row hand-made restaurant fixture
    ├── test_config.py
    ├── test_cleaning.py         # cleaning functions + ingest transform
    ├── test_retrieval.py        # models, repository, keyword map, filters, relaxation
    ├── test_llm.py              # prompt payload + LLM client with a fake Anthropic client
    ├── test_llm_providers.py    # factory + OpenAI-compatible client on a mock HTTP server
    ├── test_service.py          # validation, fallback, assembly; LLM faked
    ├── test_api.py              # FastAPI TestClient; LLM faked
    ├── test_cache.py            # cache, cache key, request log
    ├── test_ui.py               # view helpers, API client, Streamlit AppTest
    ├── test_eval_checks.py      # eval checks against good and broken records
    └── eval/                    # see eval.md
        ├── cases.yaml           # preference sets + expectations
        ├── run_eval.py          # runner CLI
        ├── checks.py            # hard and grounding checks
        ├── judge.py             # LLM judge
        ├── judge_prompt.md
        ├── compare.py           # diff two results files
        ├── fixtures/            # recorded responses for testing checks.py
        └── results/             # git-ignored
```

---

## 7. Quality, Testing and Evaluation

| Layer | What to test |
|-------|--------------|
| Cleaning | `parse_rate("4.1/5") == 4.1`, `parse_rate("NEW")` is NaN, `parse_cost("1,200") == 1200`, cuisine splitting, de-duplication. |
| Retrieval | Each filter on its own, budget band edges, relaxation order, empty-result path. |
| Service | With a mocked LLM: unknown IDs dropped, short lists topped up, fallback on exception, refusal path. |
| API | `/recommendations` happy path and 422 validation, using FastAPI `TestClient`. |
| Cache and logs | TTL, LRU eviction, key normalization, fallback not cached, one log line per request with no free text. |
| UI | Display helpers and error parsing as unit tests; the real page run headless with Streamlit `AppTest` against a fake API (cards, banners, empty state, errors, escaping). |
| LLM quality (eval) | 20–30 hand-written preference cases. Automatic checks: every pick is in the candidate set; every pick meets the hard filters; each explanation mentions at least one real fact (cuisine, rating or cost) from its restaurant. Review a sample by hand for tone and relevance. Re-run whenever the prompt, model or effort level changes. |

---

## 8. Configuration

| Setting | Default | Purpose |
|---------|---------|---------|
| `LLM_PROVIDER` | `anthropic` | `anthropic` or `openai_compatible` (see §4.6). |
| `LLM_MODEL` | `claude-opus-5-5` | Model used for ranking; the provider's model id. A startup warning fires if a non-Anthropic provider keeps the Claude default. |
| `LLM_BASE_URL` | unset | `openai_compatible`: base URL (default `https://api.openai.com/v1`) or a full `.../chat/completions` URL. `anthropic`: optional gateway. |
| `LLM_API_KEY` | unset | Key for any provider (Anthropic also accepts `ANTHROPIC_API_KEY`). |
| `LLM_JSON_MODE` | `json_schema` | `openai_compatible`: `json_schema` or `json_object`. |
| `LLM_AUTH_HEADER` | `Authorization` | `openai_compatible`: `Authorization` sends `Bearer <key>`; any other name (e.g. `api-key` for Azure) sends the raw key. |
| `LLM_MAX_TOKENS` | unset | `openai_compatible`: output cap; unset uses the provider's default. |
| `LLM_SEND_EFFORT` | `false` | `openai_compatible`: send `LLM_EFFORT` as `reasoning_effort` (reasoning models only). |
| `LLM_EFFORT` | `medium` | Reasoning effort; tune with the eval. |
| `LLM_TIMEOUT_S` | `60` | Per-request timeout. |
| `LLM_MAX_RETRIES` | `2` | SDK retries per request. Worst-case wait is about `LLM_TIMEOUT_S × (LLM_MAX_RETRIES + 1)`; see [edge-case.md](edge-case.md) LLM-33. |
| `MAX_CANDIDATES` | `25` | Candidates sent to the LLM. |
| `BUDGET_LOW_MAX` / `BUDGET_MEDIUM_MAX` | `500` / `1500` | ₹ for two; budget band edges. |
| `CACHE_TTL_S` | `3600` | Response cache lifetime (0 turns the cache off). |
| `CACHE_MAX_ENTRIES` | `1000` | Most cached responses kept per process (LRU). |
| `LLM_CALL_LIMIT` | `50` | Most LLM calls in any `LLM_CALL_WINDOW_H` window (0 = no limit). Past it, results are ranked by rating without the LLM (`fallback_reason: "call_limit"`). In memory, per process. |
| `LLM_CALL_WINDOW_H` | `12` | Length of the sliding window for `LLM_CALL_LIMIT`, in hours. |
| `RATE_LIMIT` | `10/minute;100/day` | Per-client limits on `POST /recommendations` (`limits` syntax, `;`-separated; empty = off). Past it: 429 with `Retry-After`. In memory, per process. |
| `TRUST_FORWARDED_FOR` | `false` | Key the rate limit on the last `X-Forwarded-For` entry (the proxy's). The Docker image sets `true`. |
| `LOG_FORMAT` | `json` | `json` (one object per line) or `text`. |
| `API_URL` | `http://localhost:8000` | Where the UI finds the API. |
| `UI_TIMEOUT_S` | `200` | How long the UI waits for `/recommendations`. Must exceed the worst-case LLM wait; the API logs a warning at startup if it doesn't (CFG-07). |
| `CORS_ORIGINS` | `["http://localhost:8501", "http://127.0.0.1:8501"]` | Browser origins allowed to call the API (JSON list). |
| `ANTHROPIC_API_KEY` | unset | Optional API key (see Credentials). |

Settings live in `recommender/config.py` and are checked at startup. The app refuses to start if:
- `LLM_EFFORT` isn't one of `low`, `medium`, `high`, `xhigh`, `max`.
- A budget threshold isn't positive, or `BUDGET_LOW_MAX` isn't below `BUDGET_MEDIUM_MAX`.
- `MAX_CANDIDATES` is below 10 (the largest allowed `top_k`).

**Tuned values:** `LLM_EFFORT` and `MAX_CANDIDATES` are still the starting defaults. Phase 7's tuning runs (eval.md §7) need credentials; record the chosen values, the results files and a one-line reason here once they've run.

**Credentials:** for local development, run `ant auth login` (the SDK picks the credentials up automatically), or set `ANTHROPIC_API_KEY` in `.env`. The SDK doesn't read `.env` itself, so the settings load the key and the LLM client passes it on explicitly. The key is stored as a secret and is never printed with the settings. Never commit keys.

---

## 9. Non-Functional Considerations

- **Latency:** filtering takes milliseconds. The LLM call dominates (a few seconds). Show a spinner, cache repeat queries, and use the eval to check whether a lower effort level is fast enough without losing quality.
- **Cost:** the eval dry run estimates 1–8k input tokens per request (about 7–8k when all 25 candidates are sent, ~2k for 5 candidates), more than the first guess of 3–6k, plus output and thinking tokens. That is roughly $0.05–0.08 per uncached request on Claude Opus 5.5 ($4 / $20 per million tokens). Bounded by `MAX_CANDIDATES` and `top_k`; the cache removes repeat costs. Confirm with `response.usage` on the first live eval run; `MAX_CANDIDATES=15` is the obvious lever if it's too high.
- **Reliability:** the deterministic fallback means the app always returns results when matching restaurants exist.
- **Data freshness:** the dataset is a static snapshot. Show this in the UI (e.g. "Data: Zomato Bangalore snapshot").
- **Privacy:** no user accounts. Only the preferences are sent to the LLM.

---

## 10. Build Plan (phases)

The build has 9 phases. This table summarizes them. [implementation-plan.md](implementation-plan.md) has the full task lists, dependencies and exit criteria, and is the source of truth if the two differ.

| Phase | Name | Deliverable | Done when |
|-------|------|-------------|-----------|
| 0 | Project setup | Folder layout, `pyproject.toml`, `config.py`, `.env.example`, `.gitignore` | Install succeeds; settings load with defaults; tests and lint pass. |
| 1 | Data ingestion & preprocessing | `ingest.py`, `cleaning.py`, Parquet and metadata | Cleaning tests pass; row counts and NaN rates are logged and reasonable. |
| 2 | Data access & candidate retrieval | `repository.py`, `retrieval.py`, input models | Filter and relaxation tests pass; a sample query returns sensible candidates. |
| 3 | LLM integration | `prompt.py`, `schemas.py`, `client.py`, `scripts/try_llm.py` | A real call returns valid `LLMRecommendation` for 3 sample queries. |
| 4 | Recommendation service | `service.py`, output models | Mocked tests cover validation, top-up, fallback and refusal. |
| 5 | API layer | `api/main.py` | `/meta` and `/recommendations` work through `TestClient` and `curl`. |
| 6 | User interface | `ui/app.py` | End-to-end demo: form → cards with explanations. |
| 7 | Evaluation & tuning | `tests/eval/` (see [eval.md](eval.md)) | Eval passes; effort level and candidate count chosen from measurements. |
| 8 | Hardening & handover | Cache, logging, `Makefile`, `README.md` | A new developer can run the demo from the README; repeat queries hit the cache. |

---

## 11. Future Extensions

- **Semantic retrieval:** embed `dish_liked` and review snippets to match free-text wishes ("rooftop with live music") before the LLM step.
- **Conversational refinement:** "cheaper", "more like #2". Keep the session state and re-rank the existing candidates.
- **Multi-city data:** add other city datasets behind the same `RestaurantRepository` interface, and make the location input a city plus a neighborhood.
- **Streaming responses:** stream the summary to the UI while picks are still being validated.
