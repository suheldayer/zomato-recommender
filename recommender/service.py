"""Recommendation service: retrieval -> LLM -> validation -> response (architecture.md §4.7–4.8).

The LLM only chooses, orders and explains. Every fact shown to the user comes from the
dataset row. Edge-case IDs refer to edge-case.md.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import pandas as pd

from recommender.cache import TTLCache, cache_key
from recommender.config import Settings, get_settings
from recommender.data.repository import RestaurantRepository
from recommender.formatting import format_inr
from recommender.limits import LLMCallLimiter
from recommender.llm.base import BaseLLMClient, LLMResult, LLMUnavailable
from recommender.llm.prompt import PROMPT_VERSION, build_payload
from recommender.llm.schemas import LLMRecommendation
from recommender.models import Recommendation, RecommendationResponse, UserPreferences
from recommender.retrieval import CandidateRetriever, RetrievalResult

log = logging.getLogger("recommender.service")
request_log = logging.getLogger("recommender.requests")

MAX_EXPLANATION_CHARS = 600  # LLM-16

# LLM failures that mean the setup is wrong rather than a passing problem (LLM-36, LLM-37)
MISCONFIGURED_REASONS = {"auth", "no_credentials", "bad_request"}


@dataclass
class Pick:
    restaurant_id: str
    explanation: str
    ai_generated: bool
    preference_match: list[str] = field(default_factory=list)


@dataclass
class ValidatedPicks:
    picks: list[Pick]
    dropped_ids: list[str]  # LLM picks that weren't candidates or were repeats
    topped_up: int  # picks added from the pre-scored list


@dataclass
class Trace:
    """What happened inside one `recommend` call. Used for request logs and the eval."""

    retrieval: RetrievalResult | None = None  # None when served from the cache
    llm_called: bool = False
    llm_result: LLMResult | None = None  # raw model output, before validation
    llm_error: str | None = None  # LLMUnavailable reason
    validated: ValidatedPicks | None = None
    cached: bool = False
    latency_s: float = 0.0


# --- Explanations ------------------------------------------------------------------------


def template_explanation(row: pd.Series) -> str:
    """A factual one-liner used when the LLM's explanation isn't available."""
    parts = []
    rating, votes = row.get("rating"), int(row.get("votes") or 0)
    if pd.notna(rating):
        noun = "vote" if votes == 1 else "votes"
        parts.append(f"Rated {float(rating):.1f} from {votes:,} {noun}")
    elif bool(row.get("is_new")):
        parts.append("New, not yet rated")
    else:
        parts.append("No rating yet")
    cuisines = list(row.get("cuisines") or [])
    if cuisines:
        parts.append(", ".join(cuisines[:3]))
    cost = row.get("cost_for_two")
    if pd.notna(cost):
        parts.append(f"{format_inr(int(cost))} for two")
    return "; ".join(parts) + "."


def tidy_explanation(text: str) -> str:
    """Collapse whitespace and cut very long text at a sentence boundary (LLM-16)."""
    text = " ".join(text.split())
    if len(text) <= MAX_EXPLANATION_CHARS:
        return text
    cut = text[:MAX_EXPLANATION_CHARS]
    sentence_end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if sentence_end > MAX_EXPLANATION_CHARS // 2:
        return cut[: sentence_end + 1]
    space = cut.rfind(" ")
    return cut[: space if space > 0 else len(cut)].rstrip(" ,;:-") + "…"


# --- Validation and fallback ---------------------------------------------------------------


def validate_picks(llm: LLMRecommendation, candidates: pd.DataFrame, top_k: int) -> ValidatedPicks:
    """Keep only valid LLM picks, in rank order, and top up from the pre-scored list."""
    rows = candidates.set_index("restaurant_id", drop=False)
    wanted = min(top_k, len(candidates))

    # LLM-14: order by rank, then by position, whatever the numbering looks like
    ordered = sorted(enumerate(llm.picks), key=lambda item: (item[1].rank, item[0]))
    picks: list[Pick] = []
    seen: set[str] = set()
    dropped: list[str] = []
    for _, pick in ordered:
        rid = pick.restaurant_id.strip()
        if rid not in rows.index or rid in seen:  # LLM-10, LLM-11
            dropped.append(pick.restaurant_id)
            continue
        seen.add(rid)
        if len(picks) == wanted:  # LLM-12: extra picks are ignored
            continue
        explanation = tidy_explanation(pick.explanation)
        if explanation:
            picks.append(Pick(rid, explanation, True, list(pick.preference_match)))
        else:  # LLM-15
            picks.append(Pick(rid, template_explanation(rows.loc[rid]), False))

    topped_up = 0
    for rid in candidates["restaurant_id"]:  # LLM-13, SVC-03: best remaining candidates
        if len(picks) >= wanted:
            break
        if rid in seen:
            continue
        seen.add(rid)
        picks.append(Pick(rid, template_explanation(rows.loc[rid]), False))
        topped_up += 1

    if dropped:
        log.warning("Dropped LLM picks that weren't valid candidates: %s", dropped)
    return ValidatedPicks(picks=picks, dropped_ids=dropped, topped_up=topped_up)


def fallback_picks(candidates: pd.DataFrame, top_k: int) -> list[Pick]:
    """The pre-scored best `top_k` candidates with factual template explanations."""
    return [
        Pick(row["restaurant_id"], template_explanation(row), False)
        for _, row in candidates.head(top_k).iterrows()
    ]


def clean_url(url: object) -> str | None:
    """Drop Zomato's long tracking query string; keep only https Zomato links (UI-31)."""
    if not isinstance(url, str) or not url.startswith("https://www.zomato.com/"):
        return None
    return url.split("?", 1)[0]


def assemble(picks: list[Pick], candidates: pd.DataFrame) -> list[Recommendation]:
    """Build result cards. Facts come from the candidate rows, never from the LLM (SVC-05)."""
    rows = candidates.set_index("restaurant_id", drop=False)
    cards: list[Recommendation] = []
    for pick in picks:
        if pick.restaurant_id not in rows.index:  # SVC-04: shouldn't happen
            log.error("Pick %s has no dataset row; dropping it", pick.restaurant_id)
            continue
        row = rows.loc[pick.restaurant_id]
        cards.append(
            Recommendation(
                rank=len(cards) + 1,
                restaurant_id=row["restaurant_id"],
                name=row["name"],
                cuisines=list(row["cuisines"]),
                rating=None if pd.isna(row["rating"]) else float(row["rating"]),
                is_new=bool(row["is_new"]),
                votes=int(row["votes"]),
                cost_for_two=None if pd.isna(row["cost_for_two"]) else int(row["cost_for_two"]),
                location=row["location"],
                rest_type=None if pd.isna(row["rest_type"]) else row["rest_type"],
                url=clean_url(row["url"]),
                explanation=pick.explanation,
                ai_generated=pick.ai_generated,
                preference_match=pick.preference_match,
            )
        )
    return cards


# --- Orchestrator ------------------------------------------------------------------------


class RecommendationService:
    def __init__(
        self,
        repository: RestaurantRepository,
        llm_client: BaseLLMClient,
        settings: Settings | None = None,
        retriever: CandidateRetriever | None = None,
        cache: TTLCache[RecommendationResponse] | None = None,
        call_limiter: LLMCallLimiter | None = None,
    ):
        self.settings = settings or get_settings()
        self.repository = repository
        self.retriever = retriever or CandidateRetriever(repository, self.settings)
        self.llm_client = llm_client
        self.cache = cache or TTLCache(self.settings.cache_ttl_s, self.settings.cache_max_entries)
        self.call_limiter = call_limiter or LLMCallLimiter(
            self.settings.llm_call_limit, self.settings.llm_call_window_h * 3600
        )
        # "unknown" until the first call; then "ok", "degraded" or "misconfigured" (LLM-36)
        self.llm_status = "unknown"
        self.last_llm_error: str | None = None

    def recommend(
        self, prefs: UserPreferences, *, use_cache: bool = True, request_id: str | None = None
    ) -> RecommendationResponse:
        """Raises InvalidPreferenceError for unknown locations or cuisines.

        Other unexpected errors are not caught here, so real bugs surface (SVC-07).
        """
        return self.recommend_traced(prefs, use_cache=use_cache, request_id=request_id)[0]

    def recommend_traced(
        self, prefs: UserPreferences, *, use_cache: bool = True, request_id: str | None = None
    ) -> tuple[RecommendationResponse, Trace]:
        """Like `recommend`, and also returns what happened along the way."""
        started = time.perf_counter()
        key = None
        if use_cache and self.cache.enabled:
            key = cache_key(prefs, self.settings, self.repository.dataset_version, PROMPT_VERSION)
            hit = self.cache.get(key)
            if hit is not None:
                trace = Trace(cached=True, latency_s=time.perf_counter() - started)
                self._log_request(prefs, hit, trace, request_id)
                return hit.model_copy(update={"cached": True}), trace

        response, trace = self._recommend(prefs)
        trace.latency_s = time.perf_counter() - started
        # CACHE-03: never cache a fallback answer, so the next request tries the LLM again.
        # Empty results don't depend on the LLM and are cached (CACHE-04).
        if key is not None and response.fallback_reason is None:
            self.cache.set(key, response)
        self._log_request(prefs, response, trace, request_id)
        return response, trace

    def _recommend(self, prefs: UserPreferences) -> tuple[RecommendationResponse, Trace]:
        result = self.retriever.find(prefs)
        trace = Trace(retrieval=result)
        if result.empty:  # RET-23, SVC-06: no LLM call
            response = RecommendationResponse(
                recommendations=[],
                summary=None,
                relaxations=result.relaxations,
                message=result.message,
                candidate_count=0,
                model=None,
            )
            return response, trace

        candidates = result.candidates
        payload = build_payload(prefs, candidates, result.relaxations, self.settings)
        llm_result: LLMResult | None = None
        fallback_reason: str | None = None
        if not self.call_limiter.try_acquire():
            # Spend cap reached: rank by rating without calling the LLM. Not cached
            # (CACHE-03), so the same search gets AI picks once the window frees up.
            fallback_reason = "call_limit"
            log.warning(
                "LLM call limit reached (%d per %gh); using fallback ranking",
                self.settings.llm_call_limit,
                self.settings.llm_call_window_h,
            )
        else:
            trace.llm_called = True
            try:
                llm_result = self.llm_client.rank(payload)
                self.llm_status, self.last_llm_error = "ok", None
            except LLMUnavailable as exc:
                fallback_reason = exc.reason
                self.last_llm_error = exc.reason
                self.llm_status = (
                    "misconfigured" if exc.reason in MISCONFIGURED_REASONS else "degraded"
                )
                log.warning("Using fallback ranking (reason: %s)", exc.reason)
        trace.llm_result, trace.llm_error = llm_result, fallback_reason

        summary: str | None = None
        if llm_result is not None:
            validated = validate_picks(llm_result.recommendation, candidates, prefs.top_k)
            trace.validated = validated
            picks = validated.picks
            # LLM-20: the summary may praise a dropped pick, so only keep it when none were
            # dropped. SVC-01: no summary when no AI picks are left at all.
            if not validated.dropped_ids and any(p.ai_generated for p in picks):
                summary = " ".join(llm_result.recommendation.summary.split()) or None
        else:
            picks = fallback_picks(candidates, prefs.top_k)

        cards = assemble(picks, candidates)
        any_ai = any(card.ai_generated for card in cards)
        response = RecommendationResponse(
            recommendations=cards,
            summary=summary,
            relaxations=result.relaxations,
            message=result.message,
            candidate_count=len(candidates),
            model=llm_result.model if (llm_result and any_ai) else None,
            fallback_reason=fallback_reason,
            prompt_version=PROMPT_VERSION if any_ai else None,
        )
        return response, trace

    def _log_request(
        self,
        prefs: UserPreferences,
        response: RecommendationResponse,
        trace: Trace,
        request_id: str | None,
    ) -> None:
        """One structured line per request (implementation-plan.md Phase 8).

        The free-text preference is not logged, only its length: users may type anything.
        """
        llm = trace.llm_result
        fields = {
            "event": "recommendation",
            "request_id": request_id,
            "cached": trace.cached,
            "location": prefs.location,
            "budget": prefs.budget.value if prefs.budget else None,
            "cuisines": prefs.cuisines,
            "min_rating": prefs.min_rating,
            "extras_chars": len(prefs.additional_preferences),
            "top_k": prefs.top_k,
            "candidate_count": response.candidate_count,
            "result_count": len(response.recommendations),
            "relaxations": len(response.relaxations),
            "ai_picks": sum(r.ai_generated for r in response.recommendations),
            "llm_called": trace.llm_called,
            "model": llm.model if llm else None,
            "prompt_version": PROMPT_VERSION if trace.llm_called else None,
            "effort": self.settings.llm_effort if trace.llm_called else None,
            "input_tokens": llm.input_tokens if llm else None,
            "output_tokens": llm.output_tokens if llm else None,
            "llm_latency_s": round(llm.latency_s, 3) if llm else None,
            "server_fallback_used": llm.fallback_used if llm else None,
            "fallback_reason": response.fallback_reason,
            "dropped_ids": trace.validated.dropped_ids if trace.validated else [],
            "topped_up": trace.validated.topped_up if trace.validated else 0,
            "latency_ms": round(trace.latency_s * 1000, 1),
        }
        request_log.info("recommendation", extra={"fields": fields})
