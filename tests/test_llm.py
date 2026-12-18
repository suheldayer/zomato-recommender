"""Tests for the prompt builder and LLM client, using a fake Anthropic client (no network)."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from pydantic import ValidationError

from recommender.llm.client import FALLBACK_BETA, LLMClient, LLMUnavailable
from recommender.llm.prompt import PROMPT_VERSION, SYSTEM_PROMPT, build_payload
from recommender.llm.schemas import LLMRecommendation, RankedPick
from recommender.models import UserPreferences
from recommender.retrieval import CandidateRetriever

# --- Prompt / payload --------------------------------------------------------------------


@pytest.fixture
def retrieval(repo, settings):
    prefs = UserPreferences(location="Indiranagar", budget="medium", cuisines=["Italian"],
                            min_rating=4.0, additional_preferences="family-friendly")  # fmt: skip
    return prefs, CandidateRetriever(repo, settings).find(prefs)


def test_system_prompt_is_fixed_text():
    assert "{" not in SYSTEM_PROMPT  # no per-request placeholders: identical on every request
    assert PROMPT_VERSION


def test_payload_contains_every_candidate_and_only_needed_fields(retrieval, settings):
    prefs, result = retrieval
    payload = json.loads(build_payload(prefs, result.candidates, result.relaxations, settings))
    sent_ids = [c["id"] for c in payload["candidates"]]
    assert sent_ids == list(result.candidates["restaurant_id"])
    forbidden = {"address", "url", "phone", "restaurant_id", "budget_band", "score",
                 "_cuisine_keys", "_rest_type_keys", "_listing_keys", "reviews_list",
                 "menu_item"}  # fmt: skip
    for candidate in payload["candidates"]:
        assert not forbidden & set(candidate)
    assert payload["preferences"]["budget_for_two"] == "medium (₹501–₹1,500)"
    assert payload["preferences"]["additional_preferences"] == "family-friendly"


def test_payload_pick_count_capped(repo, settings):  # LLM-03, LLM-04
    prefs = UserPreferences(location="Ulsoor", top_k=5)
    result = CandidateRetriever(repo, settings).find(prefs)
    payload = json.loads(build_payload(prefs, result.candidates, result.relaxations, settings))
    assert payload["pick_count"] == 1


def test_payload_nulls_are_json_null(repo, settings):  # LLM-01
    prefs = UserPreferences(location="Indiranagar", cuisines=["Italian"], top_k=10)
    result = CandidateRetriever(repo, settings).find(prefs)
    text = build_payload(prefs, result.candidates, [], settings)
    assert "NaN" not in text and "<NA>" not in text
    by_id = {c["id"]: c for c in json.loads(text)["candidates"]}
    assert by_id["r_it07"]["rating"] is None and by_id["r_it07"]["new_unrated"] is True
    assert by_id["r_it08"]["cost_for_two"] is None


def test_payload_escapes_special_characters(restaurants_df, settings):  # LLM-02
    from recommender.data.repository import RestaurantRepository

    df = restaurants_df.copy()
    df.loc[0, "name"] = 'Café "Quote" \\ 🍕'
    repo = RestaurantRepository(df, {}, settings)
    prefs = UserPreferences(location="Indiranagar", top_k=10)
    result = CandidateRetriever(repo, settings).find(prefs)
    payload = json.loads(build_payload(prefs, result.candidates, [], settings))
    assert 'Café "Quote" \\ 🍕' in [c["name"] for c in payload["candidates"]]


def test_payload_location_only_when_mixed(repo, settings):
    prefs = UserPreferences(location="Indiranagar", top_k=3)
    result = CandidateRetriever(repo, settings).find(prefs)
    payload = json.loads(build_payload(prefs, result.candidates, [], settings))
    assert "location" not in payload["candidates"][0]


def test_payload_size_is_bounded(repo, settings):  # LLM-05
    prefs = UserPreferences(location="Indiranagar", top_k=10)
    result = CandidateRetriever(repo, settings).find(prefs)
    assert len(build_payload(prefs, result.candidates, [], settings)) < 25 * 1200


# --- Fake Anthropic client -------------------------------------------------------------------

GOOD = LLMRecommendation(
    picks=[RankedPick(restaurant_id="r_it01", rank=1, explanation="Rated 4.6.",
                      preference_match=["Italian"])],
    summary="Alpha is best.",
)  # fmt: skip


def fake_response(parsed=GOOD, stop_reason="end_turn", model="claude-opus-5-5", fallback=False):
    iterations = [SimpleNamespace(type="fallback_message")] if fallback else []
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        model=model,
        usage=SimpleNamespace(input_tokens=4200, output_tokens=900, iterations=iterations),
        _request_id="req_test",
    )


class FakeAnthropic:
    def __init__(self, response=None, error=None):
        self.calls = []
        self._response, self._error = response, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


def client_with(settings, **kwargs):
    fake = FakeAnthropic(**kwargs)
    return LLMClient(settings, client=fake), fake


def test_rank_success_and_request_shape(settings):
    client, fake = client_with(settings, response=fake_response())
    result = client.rank('{"pick_count":1}')
    assert result.recommendation == GOOD
    assert (result.input_tokens, result.output_tokens) == (4200, 900)
    assert result.request_id == "req_test" and result.fallback_used is False
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["max_tokens"] == 16000
    assert call["system"] == SYSTEM_PROMPT
    assert call["output_format"] is LLMRecommendation
    assert call["output_config"] == {"effort": "medium"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert "thinking" not in call and "temperature" not in call


def test_effort_from_settings(settings):
    s = settings.model_copy(update={"llm_effort": "low"})
    client, fake = client_with(s, response=fake_response())
    client.rank("{}")
    assert fake.calls[0]["output_config"] == {"effort": "low"}


def test_fallback_model_recorded(settings):  # LLM-39
    client, _ = client_with(
        settings, response=fake_response(model="claude-opus-4-8", fallback=True)
    )
    result = client.rank("{}")
    assert result.model == "claude-opus-4-8" and result.fallback_used is True


@pytest.mark.parametrize(
    "response,reason",
    [
        (fake_response(stop_reason="refusal", parsed=None), "refusal"),  # LLM-30
        (fake_response(stop_reason="max_tokens", parsed=None), "truncated"),  # LLM-31
        (fake_response(parsed=None), "invalid_output"),  # LLM-32
    ],
)
def test_unusable_responses(settings, response, reason):
    client, _ = client_with(settings, response=response)
    with pytest.raises(LLMUnavailable) as exc:
        client.rank("{}")
    assert exc.value.reason == reason


_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _status_error(cls, status):
    return cls("boom", response=httpx2.Response(status, request=_REQUEST), body=None)


def _validation_error():
    try:
        LLMRecommendation.model_validate({"picks": "nope"})
    except ValidationError as exc:
        return exc


@pytest.mark.parametrize(
    "error,reason",
    [
        (_status_error(anthropic.AuthenticationError, 401), "auth"),  # LLM-36
        (_status_error(anthropic.PermissionDeniedError, 403), "auth"),
        (_status_error(anthropic.BadRequestError, 400), "bad_request"),  # LLM-37
        (_status_error(anthropic.NotFoundError, 404), "bad_request"),  # CFG-05
        (_status_error(anthropic.RateLimitError, 429), "rate_limited"),  # LLM-34
        (_status_error(anthropic.InternalServerError, 500), "api_error_500"),  # LLM-35
        (_status_error(anthropic.APIStatusError, 529), "api_error_529"),
        (anthropic.APITimeoutError(request=_REQUEST), "timeout"),  # LLM-33
        (anthropic.APIConnectionError(request=_REQUEST), "connection"),  # LLM-38
        (_validation_error(), "invalid_output"),  # LLM-32
        (TypeError("Could not resolve authentication method."), "no_credentials"),  # LLM-40
    ],
)
def test_api_errors_become_llm_unavailable(settings, error, reason):
    client, _ = client_with(settings, error=error)
    with pytest.raises(LLMUnavailable) as exc:
        client.rank("{}")
    assert exc.value.reason == reason


def test_unrelated_type_error_is_not_hidden(settings):  # SVC-07: real bugs surface
    client, _ = client_with(settings, error=TypeError("unexpected keyword"))
    with pytest.raises(TypeError):
        client.rank("{}")


def test_real_client_construction_needs_no_key(settings, monkeypatch):  # LLM-40
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = LLMClient(settings)
    assert client.model == "claude-opus-5-5"


def test_schema_round_trip():
    data = {"picks": [{"restaurant_id": "r_1", "rank": 1, "explanation": "x",
                       "preference_match": []}], "summary": "s"}  # fmt: skip
    assert LLMRecommendation.model_validate(data).picks[0].restaurant_id == "r_1"
