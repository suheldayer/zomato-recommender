"""Tests for the recommendation service with a fake LLM client. IDs refer to edge-case.md."""

import pytest

from recommender.data.repository import InvalidPreferenceError
from recommender.llm.client import LLMResult, LLMUnavailable
from recommender.llm.schemas import LLMRecommendation, RankedPick
from recommender.models import UserPreferences
from recommender.service import (
    RecommendationService,
    clean_url,
    template_explanation,
    tidy_explanation,
    validate_picks,
)

# Indiranagar, medium, Italian, >=4.0 gives these candidates in pre-score order:
# r_it01 (4.6, 3000v), r_cf01 (4.5, 2000v), r_it02 (4.4, 800v), r_it03 (4.1, 200v)
PREFS = UserPreferences(location="Indiranagar", budget="medium", cuisines=["Italian"],
                        min_rating=4.0, top_k=3)  # fmt: skip


def pick(rid, rank, explanation="Great fit.", match=("Italian",)):
    return RankedPick(restaurant_id=rid, rank=rank, explanation=explanation,
                      preference_match=list(match))  # fmt: skip


def llm_answer(*picks, summary="A good set of choices."):
    return LLMRecommendation(picks=list(picks), summary=summary)


class FakeLLM:
    def __init__(self, answer=None, error=None, model="claude-opus-5-5"):
        self.answer, self.error, self.model, self.calls = answer, error, model, []

    def rank(self, payload):
        self.calls.append(payload)
        if self.error:
            raise self.error
        return LLMResult(
            recommendation=self.answer,
            model=self.model,
            input_tokens=1,
            output_tokens=1,
            latency_s=0.1,
            request_id="req",
            fallback_used=False,
        )


@pytest.fixture
def make_service(repo, settings):
    def _make(**kwargs):
        llm = FakeLLM(**kwargs)
        return RecommendationService(repo, llm, settings), llm

    return _make


def ids(response):
    return [r.restaurant_id for r in response.recommendations]


# --- Orchestrator --------------------------------------------------------------------------


def test_happy_path(make_service):
    answer = llm_answer(pick("r_it02", 1, "Beta is lovely."), pick("r_it01", 2), pick("r_it03", 3))
    service, llm = make_service(answer=answer)
    response = service.recommend(PREFS)
    assert ids(response) == ["r_it02", "r_it01", "r_it03"]
    assert [r.rank for r in response.recommendations] == [1, 2, 3]
    assert all(r.ai_generated for r in response.recommendations)
    assert response.recommendations[0].explanation == "Beta is lovely."
    assert response.recommendations[0].preference_match == ["Italian"]
    assert response.summary == "A good set of choices."
    assert response.model == "claude-opus-5-5" and response.fallback_reason is None
    assert response.prompt_version and response.candidate_count == 4
    assert service.llm_status == "ok"
    assert len(llm.calls) == 1


def test_hallucinated_ids_dropped_and_topped_up(make_service):  # LLM-10, LLM-13, LLM-20
    answer = llm_answer(pick("r_fake", 1), pick("r_it02", 2), pick("r_ko01", 3))
    (response,) = (make_service(answer=answer)[0].recommend(PREFS),)
    assert ids(response) == ["r_it02", "r_it01", "r_cf01"]  # r_ko01 isn't a candidate here
    assert [r.ai_generated for r in response.recommendations] == [True, False, False]
    assert response.summary is None  # summary may mention a dropped pick


def test_duplicate_ids_dropped(make_service):  # LLM-11
    answer = llm_answer(pick("r_it01", 1, "First."), pick("r_it01", 2, "Again."), pick("r_it03", 3))
    response = make_service(answer=answer)[0].recommend(PREFS)
    assert ids(response) == ["r_it01", "r_it03", "r_cf01"]
    assert response.recommendations[0].explanation == "First."


def test_too_few_picks_topped_up_keeps_summary(make_service):  # LLM-13, SVC-02, SVC-03
    response = make_service(answer=llm_answer(pick("r_cf01", 1)))[0].recommend(PREFS)
    assert ids(response) == ["r_cf01", "r_it01", "r_it02"]
    assert [r.ai_generated for r in response.recommendations] == [True, False, False]
    assert response.summary == "A good set of choices."  # nothing was dropped
    assert response.recommendations[1].explanation.startswith("Rated 4.6 from 3,000 votes")


def test_no_picks_at_all(make_service):  # SVC-01
    response = make_service(answer=llm_answer(summary="Nothing."))[0].recommend(PREFS)
    assert ids(response) == ["r_it01", "r_cf01", "r_it02"]
    assert not any(r.ai_generated for r in response.recommendations)
    assert response.summary is None and response.model is None


def test_too_many_picks_truncated(make_service):  # LLM-12
    answer = llm_answer(
        *(pick(r, i) for i, r in enumerate(["r_it03", "r_it02", "r_it01", "r_cf01"], 1))
    )
    response = make_service(answer=answer)[0].recommend(PREFS)
    assert ids(response) == ["r_it03", "r_it02", "r_it01"]


def test_messy_ranks_sorted_and_renumbered(make_service):  # LLM-14
    answer = llm_answer(pick("r_it03", 7), pick("r_it01", 0), pick("r_it02", 7))
    response = make_service(answer=answer)[0].recommend(PREFS)
    assert ids(response) == ["r_it01", "r_it03", "r_it02"]
    assert [r.rank for r in response.recommendations] == [1, 2, 3]


def test_empty_explanation_uses_template(make_service):  # LLM-15
    answer = llm_answer(pick("r_it01", 1, "   "), pick("r_it02", 2), pick("r_it03", 3))
    first = make_service(answer=answer)[0].recommend(PREFS).recommendations[0]
    assert first.ai_generated is False
    assert first.explanation == "Rated 4.6 from 3,000 votes; Italian; ₹1,500 for two."


@pytest.mark.parametrize(
    "reason,status",
    [("timeout", "degraded"), ("refusal", "degraded"), ("rate_limited", "degraded"),
     ("no_credentials", "misconfigured"), ("auth", "misconfigured"),
     ("bad_request", "misconfigured")],
)  # fmt: skip
def test_llm_unavailable_uses_full_fallback(make_service, reason, status):  # LLM-30..40
    service, _ = make_service(error=LLMUnavailable(reason))
    response = service.recommend(PREFS)
    assert ids(response) == ["r_it01", "r_cf01", "r_it02"]  # pre-score order
    assert not any(r.ai_generated for r in response.recommendations)
    assert response.summary is None and response.model is None and response.prompt_version is None
    assert response.fallback_reason == reason
    assert service.llm_status == status


def test_status_recovers_after_success(make_service, repo, settings):
    service, llm = make_service(error=LLMUnavailable("timeout"))
    service.recommend(PREFS)
    llm.error, llm.answer = None, llm_answer(pick("r_it01", 1))
    service.recommend(PREFS)
    assert service.llm_status == "ok" and service.last_llm_error is None


def test_no_candidates_never_calls_llm(make_service):  # RET-23, SVC-06
    service, llm = make_service(answer=llm_answer())
    response = service.recommend(UserPreferences(location="Ulsoor", cuisines=["Sushi"],
                                                 min_rating=4.5))  # fmt: skip
    assert response.recommendations == [] and llm.calls == []
    assert response.message and "No restaurants match" in response.message
    assert response.candidate_count == 0


def test_short_result_message_and_relaxations_passed_through(make_service):  # RET-22
    service, _ = make_service(answer=llm_answer(pick("r_ul01", 1)))
    response = service.recommend(UserPreferences(location="Ulsoor", top_k=5))
    assert ids(response) == ["r_ul01"]
    assert response.message == "Only 1 restaurant matches these preferences."
    relaxed = service.recommend(
        UserPreferences(
            location="Indiranagar", budget="low", cuisines=["Italian"], min_rating=4.0, top_k=3
        )
    )
    assert relaxed.relaxations and "budget" in relaxed.relaxations[0]


def test_displayed_facts_equal_source_rows(make_service, repo):  # SVC-05
    answer = llm_answer(pick("r_it02", 1, "It has a 5.0 rating and costs ₹99!"), pick("r_it01", 2))
    response = make_service(answer=answer)[0].recommend(PREFS)
    source = repo.dataframe().set_index("restaurant_id")
    for card in response.recommendations:
        row = source.loc[card.restaurant_id]
        assert card.name == row["name"]
        assert card.cuisines == list(row["cuisines"])
        assert card.rating == float(row["rating"])
        assert card.votes == int(row["votes"])
        assert card.cost_for_two == int(row["cost_for_two"])
        assert card.location == row["location"]
        assert card.rest_type == row["rest_type"]
        assert card.url == row["url"].split("?")[0]


def test_missing_values_shown_as_none(make_service):
    prefs = UserPreferences(location="Indiranagar", cuisines=["Italian"], top_k=10)
    response = make_service(error=LLMUnavailable("timeout"))[0].recommend(prefs)
    cards = {c.restaurant_id: c for c in response.recommendations}
    assert cards["r_it07"].rating is None and cards["r_it07"].is_new is True
    assert cards["r_it08"].cost_for_two is None


def test_invalid_preference_propagates(make_service):
    with pytest.raises(InvalidPreferenceError):
        make_service(answer=llm_answer())[0].recommend(UserPreferences(location="Atlantis"))


def test_unexpected_errors_are_not_hidden(make_service):  # SVC-07
    service, _ = make_service(error=RuntimeError("bug"))
    with pytest.raises(RuntimeError):
        service.recommend(PREFS)


# --- Helpers -----------------------------------------------------------------------------------


def test_template_explanation_variants(repo):
    rows = repo.dataframe().set_index("restaurant_id", drop=False)
    assert template_explanation(rows.loc["r_it07"]).startswith("New, not yet rated")
    assert "for two" not in template_explanation(rows.loc["r_it08"])


def test_tidy_explanation_cuts_long_text():  # LLM-16
    long = "This is a sentence. " * 60
    out = tidy_explanation(long)
    assert len(out) <= 600 and out.endswith(".")
    assert tidy_explanation("  a \n b ") == "a b"


def test_validate_picks_counts(repo, settings):
    from recommender.retrieval import CandidateRetriever

    candidates = CandidateRetriever(repo, settings).find(PREFS).candidates
    result = validate_picks(llm_answer(pick("r_x", 1), pick("r_it01", 2)), candidates, 3)
    assert result.dropped_ids == ["r_x"] and result.topped_up == 2


@pytest.mark.parametrize(
    "url,expected",
    [
        (
            "https://www.zomato.com/bangalore/toit?context=abc",
            "https://www.zomato.com/bangalore/toit",
        ),
        ("https://www.zomato.com/bangalore/x", "https://www.zomato.com/bangalore/x"),
        ("http://evil.example/x", None),
        (None, None),
        (float("nan"), None),
    ],
)
def test_clean_url(url, expected):  # UI-31
    assert clean_url(url) == expected


# --- LLM call limit ----------------------------------------------------------------------


def test_call_limit_falls_back_without_calling_llm(repo, settings):
    answer = llm_answer(pick("r_it01", 1), pick("r_it02", 2), pick("r_it03", 3))
    llm = FakeLLM(answer=answer)
    limited = settings.model_copy(update={"llm_call_limit": 1, "cache_ttl_s": 0})
    service = RecommendationService(repo, llm, limited)

    first = service.recommend(PREFS)
    assert first.fallback_reason is None and len(llm.calls) == 1

    second = service.recommend(PREFS)
    assert len(llm.calls) == 1  # no second LLM call
    assert second.fallback_reason == "call_limit"
    assert ids(second) == ["r_it01", "r_cf01", "r_it02"]  # pre-score order
    assert not any(r.ai_generated for r in second.recommendations)
    assert service.llm_status == "ok"  # hitting the cap isn't an LLM fault


def test_call_limit_not_cached_and_cache_hits_are_free(repo, settings):
    answer = llm_answer(pick("r_it01", 1), pick("r_it02", 2), pick("r_it03", 3))
    llm = FakeLLM(answer=answer)
    service = RecommendationService(repo, llm, settings.model_copy(update={"llm_call_limit": 1}))
    service.recommend(PREFS)
    assert service.recommend(PREFS).cached  # served from cache, not counted
    assert service.call_limiter.used() == 1

    other = PREFS.model_copy(update={"top_k": 2})
    assert service.recommend(other).fallback_reason == "call_limit"
    assert not service.recommend(other).cached  # fallback was not cached (CACHE-03)
