"""Response cache and per-request logging (implementation-plan.md Phase 8, edge-case.md §6)."""

import json
import logging

from recommender.cache import TTLCache, cache_key
from recommender.config import Settings
from recommender.llm.client import LLMUnavailable
from recommender.logging_config import JsonFormatter, TextFormatter
from recommender.models import UserPreferences
from recommender.service import RecommendationService
from tests.test_service import PREFS, FakeLLM, llm_answer, pick


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


# --- TTLCache ------------------------------------------------------------------------------


def test_cache_get_set_and_expiry():
    clock = Clock()
    cache = TTLCache(ttl_s=10, max_entries=5, clock=clock)
    cache.set("a", 1)
    assert cache.get("a") == 1
    clock.now = 9.9
    assert cache.get("a") == 1
    clock.now = 10.0
    assert cache.get("a") is None and len(cache) == 0
    assert (cache.hits, cache.misses) == (2, 1)


def test_cache_evicts_least_recently_used():  # CACHE-06
    cache = TTLCache(ttl_s=100, max_entries=2)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.get("a")  # "b" is now the least recently used
    cache.set("c", 3)
    assert cache.get("b") is None
    assert cache.get("a") == 1 and cache.get("c") == 3


def test_cache_disabled_by_zero_ttl_or_size():
    for cache in (TTLCache(ttl_s=0, max_entries=10), TTLCache(ttl_s=10, max_entries=0)):
        cache.set("a", 1)
        assert not cache.enabled and cache.get("a") is None and len(cache) == 0


# --- cache_key -----------------------------------------------------------------------------

S = Settings(_env_file=None)


def key(settings=S, dataset="v1", prompt="v1", **prefs):
    base = {"location": "Indiranagar", "cuisines": ["Italian", "Chinese"]}
    return cache_key(UserPreferences(**{**base, **prefs}), settings, dataset, prompt)


def test_key_ignores_order_case_and_whitespace():  # CACHE-01, CACHE-02
    assert key() == key(location="indiranagar", cuisines=["chinese", "ITALIAN"])
    assert key(additional_preferences="Quiet  place") == key(additional_preferences="quiet place")


def test_key_changes_with_inputs_and_versions():  # CACHE-05
    base = key()
    assert key(top_k=3) != base
    assert key(budget="low") != base
    assert key(min_rating=4.0) != base
    assert key(additional_preferences="cafe") != base
    assert key(dataset="v2") != base
    assert key(prompt="v2") != base
    assert key(settings=Settings(_env_file=None, llm_effort="low")) != base
    assert key(settings=Settings(_env_file=None, llm_model="other")) != base
    assert key(settings=Settings(_env_file=None, max_candidates=40)) != base


# --- Service caching -----------------------------------------------------------------------


def make(repo, settings, **llm_kwargs):
    llm = FakeLLM(**llm_kwargs)
    return RecommendationService(repo, llm, settings), llm


ANSWER = llm_answer(pick("r_it01", 1), pick("r_it02", 2), pick("r_it03", 3))


def test_repeat_query_served_from_cache(repo, settings):
    service, llm = make(repo, settings, answer=ANSWER)
    first = service.recommend(PREFS)
    again = service.recommend(PREFS.model_copy(update={"location": " indiranagar "}))
    assert len(llm.calls) == 1
    assert not first.cached and again.cached
    assert again.recommendations == first.recommendations


def test_use_cache_false_always_calls_llm(repo, settings):
    service, llm = make(repo, settings, answer=ANSWER)
    service.recommend(PREFS, use_cache=False)
    service.recommend(PREFS, use_cache=False)
    assert len(llm.calls) == 2 and len(service.cache) == 0


def test_fallback_not_cached(repo, settings):  # CACHE-03
    service, llm = make(repo, settings, error=LLMUnavailable("timeout"))
    service.recommend(PREFS)
    second = service.recommend(PREFS)
    assert len(llm.calls) == 2 and not second.cached


def test_empty_result_cached(repo, settings):  # CACHE-04
    service, llm = make(repo, settings, answer=ANSWER)
    prefs = UserPreferences(location="Ulsoor", cuisines=["Sushi"], min_rating=4.5)
    service.recommend(prefs)
    assert service.recommend(prefs).cached and llm.calls == []


def test_cache_off_by_setting(repo):
    settings = Settings(_env_file=None, cache_ttl_s=0)
    service, llm = make(repo, settings, answer=ANSWER)
    service.recommend(PREFS)
    service.recommend(PREFS)
    assert len(llm.calls) == 2


def test_trace_exposes_raw_llm_output(repo, settings):
    answer = llm_answer(pick("r_fake", 1), pick("r_it01", 2))
    service, _ = make(repo, settings, answer=answer)
    response, trace = service.recommend_traced(PREFS, use_cache=False)
    assert trace.llm_called and trace.llm_result.recommendation is answer
    assert trace.validated.dropped_ids == ["r_fake"]
    assert len(trace.retrieval.candidates) == response.candidate_count


# --- Request log ---------------------------------------------------------------------------


def test_one_structured_log_line_per_request(repo, settings, caplog):
    service, _ = make(repo, settings, answer=ANSWER)
    prefs = PREFS.model_copy(update={"additional_preferences": "my phone is 98450 00000"})
    with caplog.at_level(logging.INFO, logger="recommender.requests"):
        service.recommend(prefs, request_id="abc123")
        service.recommend(prefs, request_id="def456")
    records = [r for r in caplog.records if r.name == "recommender.requests"]
    assert len(records) == 2
    first, second = (r.fields for r in records)
    assert first["request_id"] == "abc123" and first["cached"] is False
    assert first["llm_called"] and first["input_tokens"] == 1 and first["ai_picks"] == 3
    assert first["model"] == "claude-opus-5-5" and first["prompt_version"]
    assert second["cached"] is True and second["llm_called"] is False
    # The free text itself is never logged, only its length
    line = JsonFormatter().format(records[0])
    assert "98450" not in line and json.loads(line)["extras_chars"] == 23


def test_formatters():
    record = logging.LogRecord("recommender.x", logging.INFO, __file__, 1, "hello %s", ("you",),
                               None)  # fmt: skip
    record.fields = {"a": 1, "b": "₹500"}
    data = json.loads(JsonFormatter().format(record))
    assert data["msg"] == "hello you" and data["a"] == 1 and data["b"] == "₹500"
    assert data["level"] == "INFO" and data["logger"] == "recommender.x"
    assert TextFormatter().format(record).endswith("hello you a=1 b=₹500")
