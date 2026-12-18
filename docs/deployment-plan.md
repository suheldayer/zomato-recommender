# Deployment Plan: React Frontend on Vercel (or Render) + FastAPI Backend on Railway

This plan takes the project from this workspace to two live public URLs:

- **Frontend:** a new React app (`web/`) that replaces the Streamlit UI, hosted on **Vercel** (or **Render** as an alternative).
- **Backend:** the existing FastAPI app ([api/main.py](../api/main.py)), hosted on **Railway**.
- **Source of truth:** one **GitHub** repository. Vercel and Railway both deploy from it automatically on every push to `main`.

It follows the design in [architecture.md](architecture.md) and the rules in [edge-case.md](edge-case.md).

**Ground rule for this plan:** everything the running app needs is in the repository. The processed dataset is committed, dependencies are pinned in lock files, and nothing is downloaded or processed when a server starts.

---

## 1. Target Architecture

```text
User Browser
   │  1. loads static HTML/JS/CSS
   ▼
Vercel (or Render Static Site) ── serves web/dist  (React, built at deploy time)
   │
   │  2. browser calls the API directly over HTTPS
   │     GET /meta, POST /recommendations   (CORS: only the frontend's domain)
   ▼
Railway ── Docker container: uvicorn api.main:app
   │        restaurants.parquet + metadata.json baked into the image, loaded into memory
   │        rate limit per IP + daily LLM budget
   │  3. HTTPS, API key from Railway Variables (never in the browser)
   ▼
LLM provider (Anthropic or an OpenAI-compatible API)
```

### Why this shape

| Decision | Reason |
|---|---|
| Rewrite the UI in React (Vite + TypeScript) | Vercel and Render's free static hosting serve only static files. Streamlit needs a Python server that stays running, so it can't run there. |
| Static build, no Node server | `vite build` produces plain files, which is the simplest and fully free hosting tier on both Vercel and Render. No server-side code is needed: all logic is in the API. |
| Browser calls Railway directly (no Vercel proxy) | A recommendation can take up to about 3 minutes in the worst case (`LLM_TIMEOUT_S` × (`LLM_MAX_RETRIES` + 1)). Proxying through Vercel would hit its request time limits. |
| Railway runs a Dockerfile | It gives a reproducible build, the dataset is baked into the image, and startup takes about 1 second. |

### Free-tier reality check

Confirm current limits on each provider's pricing page before you start; they change.

| Service | Free offering (verify) | Impact on this project |
|---|---|---|
| **Vercel Hobby** | Free static hosting, automatic HTTPS, deploy previews | Enough for the frontend. Hobby is for non-commercial use. |
| **Render Static Site** | Free static hosting, never sleeps | Equivalent alternative to Vercel. |
| **Railway** | One-time trial credit, then a small free monthly credit with low RAM/CPU caps | The backend needs roughly 300–500 MB RAM. If the free tier is too tight, the Hobby plan is about $5/month. Same image also runs on Render Web Service (free, sleeps when idle) or Hugging Face Spaces (Docker). |
| **LLM provider** | Paid per token | The only real running cost. Capped by section 8. |

---

## 2. Work Breakdown (in order)

| Phase | What | Section |
|---|---|---|
| 1 | Make the backend self-contained: commit data, pin dependencies, Dockerfile | §3 |
| 2 | Add rate limiting and the LLM budget guard | §8 |
| 3 | Build the React frontend in `web/` | §4 |
| 4 | Push to GitHub | §5 |
| 5 | Deploy the backend from GitHub to Railway | §6 |
| 6 | Deploy the frontend from GitHub to Vercel (or Render) | §7 |
| 7 | Wire CORS, smoke-test, and set up auto-deploy | §6.4, §9, §10 |

Phases 1–3 are code changes in this repo; phases 4–7 are mostly clicking through dashboards.

---

## 3. Phase 1: Make the Backend Self-Contained

Goal: `git clone` + `docker build` produces a working API with **no network downloads at runtime** and **no data processing at startup**.

### 3.1 Commit the processed dataset (done; commit happens in Phase 4)

Right now `data/processed/*` is in [.gitignore](../.gitignore), and [repository.py](../recommender/data/repository.py) refuses to start without `restaurants.parquet` and `metadata.json` (API-04). Commit them:

1. Edit `.gitignore`: keep ignoring `data/raw/*` (the Hugging Face cache, large and reproducible), but **stop ignoring `data/processed/`**:

   ```gitignore
   # Data: raw download cache stays local; processed files are committed
   data/raw/*
   !data/raw/.gitkeep
   ```

2. Add a `.gitattributes` so git never alters the binary file (the repository checks the Parquet hash against `metadata.json`, DATA-55):

   ```gitattributes
   *.parquet binary
   ```

3. Regenerate once locally (`make ingest`) if you want fresh data, then commit both files **together**. They must always match, because `metadata.json` stores the Parquet file's hash.

Size: about 5.4 MB. That's fine for a normal git repository (GitHub warns at 50 MB and blocks files over 100 MB), so Git LFS isn't needed.

**Refreshing data later:** run `make ingest` locally → commit both files → push. Railway rebuilds automatically. The ingest step never runs on a server.

### 3.2 Split and pin Python dependencies (done)

[pyproject.toml](../pyproject.toml) now separates what the API runs from local-only tools:

| Group | Contents | Installed by |
|---|---|---|
| `dependencies` | pandas, pyarrow, pydantic, pydantic-settings, anthropic, fastapi, uvicorn, httpx, slowapi | the Docker image (via `requirements.txt`) |
| `[ingest]` | datasets | `make ingest` on your machine only |
| `[ui]` | streamlit | the local Streamlit UI only |
| `[dev]` | ingest + ui + pytest, ruff, pyyaml, pip-tools | `make install` / the devcontainer |

`requirements.txt` pins every runtime package (including transitive ones) to an exact version. It's generated, not hand-edited:

```bash
make lock                       # pip-compile pyproject.toml -> requirements.txt
make lock ARGS="--upgrade"      # move to the newest allowed versions
pip install -r requirements.txt && make check   # test with exactly what ships
```

Commit `requirements.txt` whenever it changes. (`slowapi` was added in Phase 2 for the rate limit.)

> "Keep dependencies in the project" means the **exact versions** are recorded in the repo (`requirements.txt`, and `web/package-lock.json` for the frontend). Packages are installed once, at **build** time, from those lock files. Nothing is installed or downloaded when the server starts or handles a request.

### 3.3 `Dockerfile` (done)

See [Dockerfile](../Dockerfile). It:

1. installs `requirements.txt` only (cached layer, rebuilt only when the lock file changes);
2. copies `recommender/`, `api/` and `data/processed/`, and runs them from `/app` (`PYTHONPATH=/app`, not installed as a package);
3. **loads the dataset during the build**, so missing or mismatched data fails the build instead of a deploy;
4. runs as a non-root user;
5. sets `TRUST_FORWARDED_FOR=true` and `CLIENT_IP_HEADER=X-Real-IP`, so the per-IP rate limit reads the client address Railway's proxy sets (§8.3);
6. starts `uvicorn api.main:app` on `$PORT` (Railway sets it; default 8000).

The image contains no Streamlit, datasets, pytest, tests, docs or `.env`.

### 3.4 `.dockerignore` (done)

[.dockerignore](../.dockerignore) keeps `.env` files, `.git`, `data/raw`, `web/`, `ui/`, `tests/`, `docs/` and caches out of the build context.

### 3.5 Railway config as code (done)

[railway.json](../railway.json) in the repo root, so build/deploy settings live in git instead of only in the dashboard:

```json
{
  "$schema": "https://railway.com/railway.schema.json",
  "build": {
    "builder": "DOCKERFILE",
    "dockerfilePath": "Dockerfile",
    "watchPatterns": ["api/**", "recommender/**", "data/processed/**", "Dockerfile",
                      ".dockerignore", "requirements.txt", "pyproject.toml", "railway.json"]
  },
  "deploy": {
    "healthcheckPath": "/health",
    "healthcheckTimeout": 60,
    "restartPolicyType": "ON_FAILURE",
    "restartPolicyMaxRetries": 5
  }
}
```

`watchPatterns` means a push that only changes `web/` or `docs/` does **not** rebuild the backend.

### 3.6 Verify locally

Phase 1 was verified without Docker (not installed in the devcontainer): a clean virtualenv with only `requirements.txt`, plus only the files the Dockerfile copies, served `/health` (12,445 restaurants), `/meta` and a 422 validation response. Run a real `docker build` once Docker is available, or let Railway's first build do it.

```bash
make check                          # lint + tests
docker build -t zomato-api .        # if Docker is available
docker run --rm -p 8000:8000 --env-file .env zomato-api
curl -s localhost:8000/health
```

> **Anthropic credentials:** locally you may use `ant auth login`. On Railway that isn't available; you **must** set an API key as a Railway Variable (§6.2).

---

## 4. Phase 3: Rewrite the Frontend in React (done)

### 4.1 Stack

| Choice | Why |
|---|---|
| **Vite + React + TypeScript** | Fast builds, static output (`web/dist`), first-class support on Vercel and Render |
| Plain `fetch` + `AbortController` | No extra HTTP library needed; supports the 200 s timeout |
| Lightweight CSS (CSS modules, or Tailwind if preferred) | No runtime dependencies |
| `npm` with a committed `package-lock.json` | Pinned frontend dependencies (`npm ci` installs exactly those) |

**Prerequisite (done):** the devcontainer installs Node.js 24 through the `node` feature in [.devcontainer/devcontainer.json](../.devcontainer/devcontainer.json) and forwards port 5173.

### 4.2 Folder layout

```text
web/
├── package.json               # scripts: dev, build, preview, lint, test, check
├── package-lock.json          # committed: pinned dependencies (npm ci)
├── vite.config.ts             # dev server on 5173 (strictPort), Vitest config
├── tsconfig*.json
├── index.html
├── .env.example               # VITE_API_URL=http://localhost:8000
├── vercel.json                # SPA fallback (§7.1)
└── src/
    ├── main.tsx
    ├── App.tsx                # loads /meta, runs searches, slow notice, cancel
    ├── api/
    │   ├── client.ts          # getMeta(), recommend(); timeouts, cancel, error mapping
    │   ├── client.test.ts
    │   └── types.ts           # mirrors MetaResponse / UserPreferences / RecommendationResponse
    ├── lib/
    │   ├── format.ts          # ported from ui/view.py: ₹ format, rating text, tips, request body
    │   └── format.test.ts
    ├── components/
    │   ├── PreferencesForm.tsx
    │   ├── RecommendationCard.tsx
    │   ├── ResultsList.tsx
    │   ├── SearchError.tsx    # 422 "Did you mean" buttons, 429, 5xx with request ID, retry
    │   └── StatusBanner.tsx
    └── styles/
        └── app.css            # one stylesheet, light and dark
```

### 4.3 Feature parity with the Streamlit UI

Port the behavior of [ui/app.py](../ui/app.py), [ui/view.py](../ui/view.py) and [ui/api_client.py](../ui/api_client.py):

| Feature | API | Notes |
|---|---|---|
| Load dropdown options on page load | `GET /meta` | locations, cuisines, rest types, budget bands with labels, `max_top_k`, `max_cuisines`, `max_additional_preferences_chars`, `snapshot_note`. Show a "Retry" button on failure. |
| Search form | `POST /recommendations` | location (required), budget, cuisines (multi-select, capped at `max_cuisines`), min rating 0–5, online order / book table (any / yes / no; "any" is sent as `null`), top_k, free text (capped length). While a search runs the button is disabled and a **Cancel** button aborts it. |
| Result cards | response `recommendations[]` | name (links to `url`), rating or "New, not yet rated", votes, ₹ cost for two, cuisines, location, explanation, and an **"AI-generated"** vs **"Ranked by rating"** label from `ai_generated` |
| Summary and banners | `summary`, `relaxations`, `message`, `fallback_reason`, `cached` | Relaxed-filter banner; fallback note when the LLM wasn't used |
| Slow request (UI-02) | none | After 10 s show "taking longer than usual"; abort at **200 s** |
| Invalid input (UI-05) | 422 `detail[0].loc / msg / input / suggestions` | Highlight the field and offer "Did you mean …" buttons; clicking one fixes the field and searches again |
| Server error (UI-06) | 5xx + `request_id` | Friendly message that shows the request ID |
| API unreachable | network error | "Can't reach the server" with retry |
| **Rate limited (new)** | **429 + `Retry-After`** | "Too many searches. Try again in N seconds." |
| Empty results | `recommendations: []` | Tips to broaden the search (from `empty_tips` in view.py) |

User-supplied and LLM text is rendered as text (React escapes by default). **Never use `dangerouslySetInnerHTML`** for explanations.

### 4.4 Configuration

The API address is a build-time variable:

```ts
// web/src/api/client.ts
const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
```

- Local: `web/.env.local` → `VITE_API_URL=http://localhost:8000`
- Vercel/Render: set `VITE_API_URL=https://<your-api>.up.railway.app` in the dashboard

`VITE_*` values are **public**: they're compiled into the JavaScript bundle. Never put an API key or any secret in a `VITE_` variable.

### 4.5 Local development

```bash
make api                       # terminal 1: FastAPI on :8000
make web-install               # once: npm ci in web/
make web                       # terminal 2: Vite on :5173
make web-test                  # lint + unit tests (Vitest)
make web-build                 # production build into web/dist
```

`http://localhost:5173` is in the default `CORS_ORIGINS` (config and `.env.example`). If your local `.env` sets `CORS_ORIGINS`, include it there too.

### 4.6 What happens to `ui/` (Streamlit)

Keep it for local use (`pip install -e '.[ui]'`, `make ui`) or delete it once the React app reaches parity. Either way it isn't deployed. If deleted, also remove `tests/test_ui.py` and the `ui*` package entry in `pyproject.toml`.

---

## 5. Phase 4: Push the Code to GitHub

### 5.1 Pre-push safety checklist

```bash
git config user.name  "Your Name"            # if not set
git config user.email "you@example.com"

git ls-files .env                # must print nothing
git status                       # .env must NOT appear
grep -rIl "sk-ant-\|sk-" --exclude-dir=.git --exclude-dir=node_modules . || true   # no keys in files
```

Must be committed:

- [ ] `data/processed/restaurants.parquet` and `data/processed/metadata.json`
- [ ] `requirements.txt`, `Dockerfile`, `.dockerignore`, `railway.json`
- [ ] `web/` including `web/package-lock.json`

Must **not** be committed:

- [ ] `.env`, `web/.env.local`
- [ ] `web/node_modules/`, `web/dist/`
- [ ] `data/raw/` (local download cache)

Add to `.gitignore`:

```gitignore
# Frontend
web/node_modules/
web/dist/
web/.env.local
web/.env*.local
```

### 5.2 First commit

The repo already has staged files on `main` but no commits yet.

```bash
git add -A
git status                       # final review
git commit -m "Initial commit: Zomato Bangalore AI restaurant recommender"
```

### 5.3 Create the GitHub repository and push

With the GitHub CLI (`gh auth login` first):

```bash
gh repo create <your-repo-name> --private --source=. --remote=origin --push
```

Or through the web UI: create an **empty** repository (no README/license, to avoid a merge conflict), then:

```bash
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

**Private vs public:** both Railway and Vercel deploy from private repositories on their free tiers. Private is recommended. Make it public only if you want it as a portfolio piece, and only after confirming no secrets were ever committed.

### 5.4 Repository settings (recommended)

- **Settings → Code security:** enable **Secret scanning** and **Push protection**, so GitHub blocks a push that contains an API key.
- **Branch protection on `main`** (optional for a solo project): require the CI check below to pass before merging.

### 5.5 CI with GitHub Actions (recommended)

`.github/workflows/ci.yml` runs tests on every push and PR, so broken code never reaches the auto-deploy:

```yaml
name: CI
on: [push, pull_request]
jobs:
  backend:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -r requirements.txt && pip install -e ".[dev]"
      - run: make check
  frontend:
    runs-on: ubuntu-latest
    defaults: { run: { working-directory: web } }
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with: { node-version: "24", cache: npm, cache-dependency-path: web/package-lock.json }
      - run: npm ci
      - run: npm run check   # lint, tests, build
```

Tests make no network or LLM calls (see the [Makefile](../Makefile) `test` target), so CI is free and needs no secrets.

---

## 6. Phase 5: Deploy the Backend (GitHub → Railway)

### 6.1 Create the service

1. Sign in at railway.com with GitHub → **New Project** → **Deploy from GitHub repo** → pick the repository and authorize Railway's GitHub app for it.
2. Railway detects the `Dockerfile` and `railway.json` in the repo root and builds the image.
3. **Settings → Source:** branch `main`, **Root Directory** empty (repo root). Auto-deploy on push is on by default.
4. **Settings → Networking → Generate Domain** → e.g. `https://zomato-api-production.up.railway.app`.
5. If not using `railway.json`, set **Healthcheck Path** `/health` under **Settings → Deploy**.
6. Keep **1 replica**: the cache and rate-limit counters live in memory (§8.5).

### 6.2 Variables (Service → Variables)

Secrets go here only. Never in git, never in the frontend.

| Variable | Example | Notes |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | or `openai_compatible` |
| `LLM_MODEL` | `claude-opus-5-5` | provider's model id; a cheaper/faster model lowers cost |
| `ANTHROPIC_API_KEY` or `LLM_API_KEY` | `<secret>` | **required on Railway** (no `ant auth login` there) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | `openai_compatible` only |
| `LLM_EFFORT` | `low` or `medium` | lower effort is cheaper and faster |
| `LLM_TIMEOUT_S` | `60` | |
| `LLM_MAX_RETRIES` | `2` | worst case ≈ 60 × 3 = 180 s, below the UI's 200 s |
| `LLM_MAX_TOKENS` | `2000` | `openai_compatible`: caps output cost per call |
| `MAX_CANDIDATES` | `25` | fewer candidates = shorter prompt = cheaper |
| `CACHE_TTL_S` | `3600` | repeat searches cost nothing |
| `LOG_FORMAT` | `json` | |
| `CORS_ORIGINS` | `["https://<your-app>.vercel.app"]` | set after §7; JSON list |
| `RATE_LIMIT` | `10/minute;100/day` | per client IP (§8.3); empty = off. Default already applies, so set it only to change it |
| `TRUST_FORWARDED_FOR` | `true` | already set by the Dockerfile; don't change on Railway |
| `LLM_CALL_LIMIT` | `50` | max LLM calls per window, all users together (§8.4); `0` = off |
| `LLM_CALL_WINDOW_H` | `12` | window length in hours |

### 6.3 Verify

```bash
curl -s https://<your-api>.up.railway.app/health
```

Expected: `"status": "ok"`, `"dataset_loaded": true`, `"restaurant_count": 12445` (or your dataset's count). Also open `/docs`.

### 6.4 After the frontend is live

Set `CORS_ORIGINS` to the exact frontend URL(s) and redeploy. Example with a custom domain plus the Vercel domain:

```text
["https://<your-app>.vercel.app","https://food.example.com"]
```

---

## 7. Phase 6: Deploy the Frontend (GitHub → Vercel or Render)

### 7.1 Option 1: Vercel (recommended)

1. Sign in at vercel.com with GitHub → **Add New → Project** → import the repository.
2. Configure:
   - **Root Directory:** `web`
   - **Framework Preset:** Vite (auto-detected)
   - **Build Command:** `npm run build` · **Output Directory:** `dist` · **Install Command:** `npm ci`
   - **Environment Variables:** `VITE_API_URL = https://<your-api>.up.railway.app` (Production; add Preview too if you want previews to work)
3. **Deploy.** You get `https://<your-app>.vercel.app`.
4. SPA fallback, so a page refresh on any path still loads the app: `web/vercel.json`

   ```json
   { "rewrites": [{ "source": "/(.*)", "destination": "/index.html" }] }
   ```

5. Skip frontend rebuilds when only backend files changed: **Settings → Git → Ignored Build Step**:

   ```bash
   git diff --quiet HEAD^ HEAD -- .
   ```

   (Run from the `web` root directory, it exits 0, meaning skip, when nothing under `web/` changed.)

**Preview deployments:** every PR gets its own URL like `https://<your-app>-git-<branch>-<user>.vercel.app`. These are blocked by CORS unless allowed. Either accept that previews can't call the API, or allow the pattern (see §8.6).

### 7.2 Option 2: Render Static Site (alternative)

1. render.com → **New → Static Site** → connect the GitHub repository.
2. Configure:
   - **Root Directory:** `web`
   - **Build Command:** `npm ci && npm run build`
   - **Publish Directory:** `dist`
   - **Environment:** `VITE_API_URL = https://<your-api>.up.railway.app`
3. **Redirects/Rewrites:** add `/*` → `/index.html`, action **Rewrite**.
4. **Build Filters:** include path `web/**` so backend-only pushes don't rebuild it.
5. You get `https://<your-app>.onrender.com`. Add it to Railway's `CORS_ORIGINS`.

Render static sites are free and don't sleep. (Only Render's *web services* sleep on the free tier.)

---

## 8. Keeping the LLM Secure and Adding Rate Limits

### 8.1 The threat

`POST /recommendations` is public. Every uncached call costs LLM tokens, and anyone can call it with `curl`, not only through your website (SEC-04 in [edge-case.md §11](edge-case.md#11-security)). The goals:

1. The **API key never leaves the backend**.
2. **No single client** can make many calls.
3. **Total spend** has a hard ceiling even under abuse.

### 8.2 Layer 1: Key handling (do all of these)

| Practice | How |
|---|---|
| Key only in Railway Variables | Never in git, never in `web/`, never in a `VITE_` variable. The browser never talks to the LLM provider. |
| Dedicated key for production | Create a separate key named e.g. `zomato-prod`, so you can revoke it without breaking local dev. |
| Provider spend cap | In the Anthropic Console (or OpenAI/other billing), set a **monthly spend limit** and email alerts at 50% / 80%. This is the final backstop: it holds even if everything else fails. |
| Rotate on suspicion | Revoke the key at the provider → add a new one in Railway Variables → Railway redeploys. |
| Never log secrets | Settings already stores keys as `SecretStr`; keep it that way. |
| GitHub push protection | §5.4 blocks accidental key commits. |

### 8.3 Layer 2: Per-IP rate limit (implemented)

`POST /recommendations` is limited per client IP with [slowapi](https://github.com/laurentS/slowapi). `/meta` and `/health` are cheap and not limited.

| Setting | Default | Meaning |
|---|---|---|
| `RATE_LIMIT` | `10/minute;100/day` | Limits per client, `;`-separated, in [`limits` syntax](https://limits.readthedocs.io/en/stable/quickstart.html#rate-limit-string-notation) (`5/second`, `20/hour`...). Empty = off. An invalid value stops the API at startup. |
| `TRUST_FORWARDED_FOR` | `false` (image: `true`) | Trust proxy headers for the client IP. |
| `CLIENT_IP_HEADER` | empty (image: `X-Real-IP`) | With the above on: read the client IP from this header first; if it's missing, use the **last** `X-Forwarded-For` entry. |

Where it lives:

- Settings: [recommender/config.py](../recommender/config.py); override via `.env` locally or Railway Variables.
- Limiter, client-IP key and 429 handler: `create_app` in [api/main.py](../api/main.py).

Behavior:

- Past the limit the API answers **429** with `{"detail": "Too many searches. Please wait a moment and try again."}` and a `Retry-After` header (seconds). Normal answers carry `X-RateLimit-Limit` / `-Remaining` / `-Reset`.
- CORS exposes `Retry-After`, so the React app can show "try again in N seconds". The Streamlit UI already does.
- Every call counts, including cache hits and unknown-location 422s. Requests rejected by body validation (malformed JSON, missing fields) don't.
- Counters are in memory: a restart resets them, and each replica counts on its own (keep 1 replica).

**Getting the real client IP.** Behind Railway every request arrives from the proxy, so the limiter must use a header the proxy writes.

- `X-Forwarded-For` is a list: the client can write any entries it likes, and each proxy **appends** the address it saw. On a single proxy the last entry is the client. **On Railway it isn't:** a live test showed the last entry is an internal hop that changes per request, so every request got a fresh counter and the limit never triggered.
- Railway's proxy also sets **`X-Real-IP`** to the client address. The image sets `CLIENT_IP_HEADER=X-Real-IP`, so that header is used, with the last `X-Forwarded-For` entry as the fallback.
- uvicorn's `--proxy-headers --forwarded-allow-ips='*'` takes the *first* `X-Forwarded-For` entry, which anyone could fake, so the Dockerfile doesn't use those flags.
- Locally, and anywhere the API is reached directly, leave `TRUST_FORWARDED_FOR=false`: then all these headers are client-written and are ignored.
- Only name a header in `CLIENT_IP_HEADER` that the proxy **overwrites**. Verify after each deploy (§9): 11 quick searches must give a 429, also when each request sends a different made-up `X-Real-IP`.
- If you ever add a second proxy in front (e.g. Cloudflare → Railway), re-check which header carries the real client address.

Tests: [tests/test_api.py](../tests/test_api.py) covers the 429 and `Retry-After`, the default 10/minute, turning the limit off, separate clients, spoofed entries, `CLIENT_IP_HEADER` with its fallback, and the CORS header. [tests/test_config.py](../tests/test_config.py) covers `RATE_LIMIT` validation.

Suggested starting values: `10/minute;100/day` per IP. Tighten them if you see abuse in the logs.

### 8.4 Layer 3: Global LLM call cap (implemented)

Per-IP limits don't stop many IPs (a botnet, or just a popular link). The app has a global ceiling on **LLM calls per time window**:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_CALL_LIMIT` | `50` | Max LLM calls in any window, across all users. `0` = no limit. |
| `LLM_CALL_WINDOW_H` | `12` | Window length in hours (sliding: the oldest call drops out after 12 h). |

Where it lives:

- Defaults: [recommender/config.py](../recommender/config.py). Override with the env vars above in `.env` locally, or in Railway Variables.
- Counter: [recommender/limits.py](../recommender/limits.py) (`LLMCallLimiter`), checked in [recommender/service.py](../recommender/service.py) right before the LLM call.

Behavior:

- Every LLM attempt counts, failed ones included (they may still be billed). Cache hits and empty results don't call the LLM, so they don't count.
- At the cap the LLM is **not called**. Users still get results ranked by rating, with `fallback_reason="call_limit"`, and the UI explains why. These answers aren't cached, so AI picks come back once the window frees up.
- `GET /health` shows `llm_calls_used`, `llm_call_limit`, `llm_call_window_h` and `llm_limit_resets_in_s`.
- The count is in memory: a restart or redeploy resets it, and each replica has its own (keep 1 replica).
- The eval (`make eval`) turns the cap off, since it needs real LLM answers; it shows its cost and asks first.

Cost ceiling ≈ `LLM_CALL_LIMIT` × cost per call × (720 h ÷ `LLM_CALL_WINDOW_H`) per month. Pick the limit from what you're willing to pay, and set the provider's monthly cap (§8.2) just above it.

### 8.5 Layer 4: Make each call cheaper

| Lever | Setting |
|---|---|
| Response cache (already built) | `CACHE_TTL_S=3600`: identical searches within an hour make no LLM call |
| Fewer candidates in the prompt | `MAX_CANDIDATES=20–25` |
| Lower reasoning effort / cheaper model | `LLM_EFFORT=low`, or a smaller `LLM_MODEL` |
| Output cap | `LLM_MAX_TOKENS` (openai_compatible) |
| Input limits (already built) | `max_length` on free text, `MAX_CUISINES`, 413 on oversized bodies (API-03) |

### 8.6 What CORS does and does not do

`CORS_ORIGINS` stops **other websites** from calling your API from their visitors' browsers. It does **not** stop `curl`, scripts or bots. That's why the rate limits above are needed. Still set it strictly:

- Exact origins only, never `*`.
- To allow Vercel preview URLs, add an `allow_origin_regex` setting (e.g. `^https://<your-app>-[a-z0-9-]+-<your-user>\.vercel\.app$`) rather than widening `CORS_ORIGINS`.

### 8.7 Things that don't work for a public frontend

- **A shared "API token" in the React app.** Anything in the JS bundle is public, so it adds no protection.
- **Hiding the Railway URL.** It's visible in the browser's network tab.

If abuse continues despite §8.3–8.4, the next steps are a bot check (Cloudflare Turnstile: the widget in React, token verification in the API) or user sign-in. Both are out of scope for the first launch.

### 8.8 Monitoring

- Railway → Logs: JSON logs include `request_id`, `status`, `duration_ms`. Watch for many `429`s from one IP, or LLM fallbacks.
- `GET /health`: `llm`, `llm_last_error`, `cache_hits`, `llm_calls_used`, `llm_limit_resets_in_s`.
- The LLM provider's usage dashboard: daily spend.

---

## 9. Post-Deployment Smoke Test

1. **API:** `https://<api>/health` → ok; `/docs` lists `/health`, `/meta`, `/recommendations`.
2. **Frontend loads:** open the Vercel/Render URL. Location and cuisine dropdowns fill from `/meta`. The browser console shows no CORS errors.
3. **End to end:** *Indiranagar, Medium, Italian, ≥ 4.0* → cards with the "AI-generated" label. Railway logs show the request with status 200.
4. **Cache:** repeat the same search → near-instant; `cache_hits` on `/health` goes up.
5. **Validation:** misspell a location via the API (`curl` with `"location": "Indranagar"`) → 422 with suggestions; in the UI, the suggestion buttons work.
6. **Rate limit:** send 11 requests in a minute with `curl` → the 11th returns `429` with `Retry-After`; the UI shows the "too many searches" message.
7. **CORS:** a request from a different origin is rejected.
8. **Secrets:** search the deployed JS bundle (browser DevTools → Sources) for your key prefix. It must not appear.

---

## 10. Day-to-Day: Updating and Redeploying

```text
edit code → make check (and npm run build in web/) → git commit → git push origin main
        │
        ├── GitHub Actions CI runs tests
        ├── Railway rebuilds only if backend paths changed (watchPatterns)
        └── Vercel/Render rebuild only if web/ changed (ignored build step / build filter)
```

| Change | What to do |
|---|---|
| Backend code | push; Railway redeploys; health check gates the switch, so a broken build never replaces the live one |
| Frontend code | push; Vercel/Render redeploys; PRs get preview URLs on Vercel |
| Dataset refresh | `make ingest` locally → commit `restaurants.parquet` + `metadata.json` together → push |
| Python dependency upgrade | `pip-compile --upgrade` → `make check` → commit `requirements.txt` |
| JS dependency upgrade | `npm update` in `web/` → `npm run build` → commit `package-lock.json` |
| Rotate LLM key | provider console → Railway Variables → automatic redeploy |
| Rollback | Railway: **Deployments → Redeploy** an earlier one. Vercel: **Deployments → Promote to Production** on an earlier one. |

---

## 11. Checklist Summary

**Phase 1: Self-contained backend**
- [x] `.gitignore` stops ignoring `data/processed/`; `.gitattributes` marks `*.parquet` binary
- [x] `pyproject.toml` split (`ingest`, `ui` extras)
- [x] `requirements.txt` pinned with pip-compile (`make lock`)
- [x] `Dockerfile`, `.dockerignore`, `railway.json`
- [ ] `docker build` run for real (no Docker here; Railway's first build covers it)

**Phase 2: LLM protection**
- [x] Per-IP rate limit on `/recommendations` + 429 handling + tests (`RATE_LIMIT`, `TRUST_FORWARDED_FOR`)
- [x] `LLM_CALL_LIMIT` / `LLM_CALL_WINDOW_H` cap with fallback + `/health` counters + tests
- [x] `Retry-After` in CORS `expose_headers`

**Phase 3: React frontend**
- [x] Node in devcontainer (Node 24 feature)
- [x] `web/` Vite + React + TS app with feature parity (§4.3) and 429 handling
- [x] `web/vercel.json`, `web/.env.example`, `package-lock.json`
- [x] Unit tests (Vitest) for the client error mapping and display helpers; `make web-test`
- [x] `http://localhost:5173` added to the default `CORS_ORIGINS`
- [ ] Click-through in a browser with a real LLM answer (not run here: it costs LLM calls)

**Phase 4: GitHub**
- [x] Safety checklist (§5.1); first commit; repo created (SHA-1, the default); pushed
- [x] CI workflow (`.github/workflows/ci.yml`): backend and frontend jobs green
- [ ] Secret scanning + push protection (repo Settings → Advanced Security)

**Phases 5–7: Deploy**
- [x] Railway: service from repo, domain, Variables, `/health` ok
- [x] Vercel: root `web`, `VITE_API_URL`, deployed (production domain `zomato-recommender-delta.vercel.app`)
- [x] Railway `CORS_ORIGINS` = frontend production URL (deployment-specific `*-<hash>-*.vercel.app` URLs are not allowed)
- [ ] Provider monthly spend cap + alerts set (Groq console)
- [x] Smoke test, automated parts: `/health`, CORS, 422 suggestions, cache, rate limit (11th → 429, fake `X-Real-IP` can't dodge it), no key in the JS bundle
- [x] Smoke test, browser parts: dropdowns fill, AI search, suggestion buttons
