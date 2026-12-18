"""HTTP API for the recommendation service (architecture.md §4.9).

Run with:  uvicorn api.main:app --reload
Docs at:   http://localhost:8000/docs

Edge-case IDs refer to edge-case.md.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from recommender.config import MAX_TOP_K, Settings, get_settings
from recommender.data.repository import InvalidPreferenceError, RestaurantRepository
from recommender.formatting import budget_range_label
from recommender.llm.factory import create_llm_client
from recommender.logging_config import configure_logging
from recommender.models import (
    MAX_ADDITIONAL_PREFERENCES_CHARS,
    MAX_CUISINES,
    Budget,
    RecommendationResponse,
    UserPreferences,
)
from recommender.service import RecommendationService

log = logging.getLogger("recommender.api")
access_log = logging.getLogger("recommender.access")

MAX_BODY_BYTES = 16 * 1024  # API-03


def get_service(request: Request) -> RecommendationService:
    return request.app.state.service


ServiceDep = Annotated[RecommendationService, Depends(get_service)]


def client_key(trust_forwarded_for: bool, client_ip_header: str = ""):
    """The rate-limit key: the client's IP address (deployment-plan.md §8.3).

    Behind a proxy, a header the proxy sets itself (`client_ip_header`, e.g. Railway's
    X-Real-IP) wins. Otherwise the last X-Forwarded-For entry is the address the proxy
    saw; the entries before it are whatever the client sent, so they're never used.
    """

    def key(request: Request) -> str:
        if trust_forwarded_for:
            if client_ip_header:
                direct = request.headers.get(client_ip_header, "").strip()
                if direct:
                    return direct
            forwarded = request.headers.get("x-forwarded-for", "")
            last = forwarded.rsplit(",", 1)[-1].strip()
            if last:
                return last
        return request.client.host if request.client else "unknown"

    return key


# --- Response models ---------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str  # "ok"
    dataset_loaded: bool
    dataset_version: str | None
    restaurant_count: int
    llm: str  # "unknown" (no call yet), "ok", "degraded" or "misconfigured" (LLM-36)
    llm_last_error: str | None
    provider: str  # LLM_PROVIDER: "anthropic" or "openai_compatible"
    model: str
    cache_entries: int
    cache_hits: int
    llm_calls_used: int  # LLM calls in the current window
    llm_call_limit: int  # LLM_CALL_LIMIT (0 = no limit)
    llm_call_window_h: float  # LLM_CALL_WINDOW_H
    llm_limit_resets_in_s: float | None  # when the oldest counted call expires


class BudgetOption(BaseModel):
    value: Budget
    label: str  # e.g. "medium (₹501–₹1,500)"
    min_cost: int | None
    max_cost: int | None


class MetaResponse(BaseModel):
    locations: list[str]
    cuisines: list[str]
    rest_types: list[str]
    budgets: list[BudgetOption]
    max_top_k: int
    max_cuisines: int
    max_additional_preferences_chars: int
    snapshot_note: str | None
    dataset_version: str | None


# --- App ---------------------------------------------------------------------------------


def create_app(
    service: RecommendationService | None = None, settings: Settings | None = None
) -> FastAPI:
    """Build the app. Pass a ready `service` in tests; otherwise it's built at startup."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for warning in settings.startup_warnings():  # CFG-07
            log.warning(warning)
        if service is not None:
            app.state.service = service
        else:
            # API-04: refuse to start without processed data (DataNotFoundError says why)
            repository = RestaurantRepository.load(settings=settings)
            app.state.service = RecommendationService(
                repository, create_llm_client(settings), settings
            )
            log.info(
                "Loaded %d restaurants (dataset %s)",
                len(repository.dataframe()),
                repository.dataset_version,
            )
        yield

    app = FastAPI(
        title="Restaurant Recommendations (Zomato Bangalore)",
        description="Filters the Zomato Bangalore dataset by your preferences, then asks an "
        "LLM to rank the matches and explain each pick.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,  # API-08
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],  # Retry-After: for the 429 message
    )

    # Per-client rate limit on /recommendations. One limiter per app, counted in memory:
    # a restart resets it, and each replica counts on its own.
    limiter = Limiter(
        key_func=client_key(settings.trust_forwarded_for, settings.client_ip_header),
        enabled=bool(settings.rate_limit),
        headers_enabled=True,  # X-RateLimit-* on answers, Retry-After on 429s
        storage_uri="memory://",
    )
    app.state.limiter = limiter

    @app.exception_handler(RateLimitExceeded)
    async def rate_limited(request: Request, exc: RateLimitExceeded):
        response = JSONResponse(
            status_code=429,
            content={"detail": "Too many searches. Please wait a moment and try again."},
        )
        # Adds Retry-After (seconds) and the X-RateLimit-* headers
        return limiter._inject_headers(response, request.state.view_rate_limit)

    @app.middleware("http")
    async def request_id_and_limits(request: Request, call_next):
        started = time.perf_counter()
        # Accept a caller's ID only if it's short and plain, so it can't pollute the logs
        given = request.headers.get("X-Request-ID", "")
        plain = given.isascii() and given.isprintable() and 0 < len(given) <= 64
        request_id = given if plain else uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:  # API-03
            response = JSONResponse(
                {"detail": f"Request body too large (max {MAX_BODY_BYTES} bytes)."},
                status_code=413,
            )
        else:
            try:
                response = await call_next(request)
            except Exception:  # SVC-07, API-07: log the bug; never leak details
                log.exception("Unhandled error (request_id=%s)", request_id)
                response = JSONResponse(
                    {"detail": "Internal server error.", "request_id": request_id},
                    status_code=500,
                )
        response.headers["X-Request-ID"] = request_id
        access_log.info(
            "request",
            extra={
                "fields": {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            },
        )
        return response

    @app.exception_handler(InvalidPreferenceError)
    async def invalid_preference(request: Request, exc: InvalidPreferenceError):
        # Same shape as FastAPI's own 422s, plus suggestions for the UI (API-10)
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {
                        "type": "invalid_preference",
                        "loc": ["body", exc.field],
                        "msg": exc.message,
                        "input": exc.value,
                        "suggestions": exc.suggestions,
                    }
                ]
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(svc: ServiceDep) -> HealthResponse:
        return HealthResponse(
            status="ok",
            dataset_loaded=True,
            dataset_version=svc.repository.dataset_version,
            restaurant_count=len(svc.repository.dataframe()),
            llm=svc.llm_status,
            llm_last_error=svc.last_llm_error,
            provider=svc.settings.llm_provider,
            model=svc.settings.llm_model,
            cache_entries=len(svc.cache),
            cache_hits=svc.cache.hits,
            llm_calls_used=svc.call_limiter.used(),
            llm_call_limit=svc.settings.llm_call_limit,
            llm_call_window_h=svc.settings.llm_call_window_h,
            llm_limit_resets_in_s=svc.call_limiter.resets_in_s(),
        )

    @app.get("/meta", response_model=MetaResponse, tags=["recommendations"])
    def meta(svc: ServiceDep) -> MetaResponse:
        """Values for the UI's dropdowns, and the input limits."""
        low, medium = svc.settings.budget_low_max, svc.settings.budget_medium_max
        ranges = {"low": (None, low), "medium": (low + 1, medium), "high": (medium + 1, None)}
        return MetaResponse(
            locations=svc.repository.get_locations(),
            cuisines=svc.repository.get_cuisines(),
            rest_types=svc.repository.get_rest_types(),
            budgets=[
                BudgetOption(
                    value=band,
                    label=budget_range_label(band.value, low, medium),
                    min_cost=ranges[band.value][0],
                    max_cost=ranges[band.value][1],
                )
                for band in Budget
            ],
            max_top_k=MAX_TOP_K,
            max_cuisines=MAX_CUISINES,
            max_additional_preferences_chars=MAX_ADDITIONAL_PREFERENCES_CHARS,
            snapshot_note=svc.repository.snapshot_note,
            dataset_version=svc.repository.dataset_version,
        )

    # A plain `def`: FastAPI runs it in a worker thread, so a slow LLM call doesn't
    # block other requests (API-06).
    @app.post(
        "/recommendations",
        response_model=RecommendationResponse,
        tags=["recommendations"],
        responses={
            422: {"description": "Invalid input; unknown values include suggestions."},
            429: {"description": "Rate limit reached; retry after `Retry-After` seconds."},
        },
    )
    @limiter.limit(settings.rate_limit or "1/second")  # unused when disabled
    def recommendations(
        prefs: UserPreferences, svc: ServiceDep, request: Request, response: Response
    ) -> RecommendationResponse:
        """Recommend restaurants. Unknown locations or cuisines return 422 with suggestions.

        A repeat of a recent query is answered from the cache (`cached: true`). Each client
        may call this `RATE_LIMIT` times (default 10 a minute and 100 a day); past that the
        answer is 429 with a `Retry-After` header.
        """
        return svc.recommend(prefs, request_id=request.state.request_id)

    return app


configure_logging(get_settings().log_format)
app = create_app()
