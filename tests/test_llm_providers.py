"""Provider-neutral LLM layer: the factory, and the OpenAI-compatible client against a
mock HTTP server (no network). The Anthropic client is covered in test_llm.py."""

import json

import httpx
import pytest

from recommender.config import Settings
from recommender.llm.base import LLMUnavailable
from recommender.llm.client import AnthropicLLMClient
from recommender.llm.factory import create_llm_client
from recommender.llm.openai_compatible import OpenAICompatibleClient, chat_url, strict_schema
from recommender.llm.prompt import SYSTEM_PROMPT
from recommender.llm.schemas import LLMRecommendation

ANSWER = {"picks": [{"restaurant_id": "r_1", "rank": 1, "explanation": "Rated 4.5.",
                     "preference_match": ["Italian"]}], "summary": "One good pick."}  # fmt: skip


def settings(**overrides):
    base = {"llm_provider": "openai_compatible", "llm_model": "gpt-test",
            "llm_api_key": "sk-test", "llm_max_retries": 2}  # fmt: skip
    return Settings(_env_file=None, **{**base, **overrides})


def completion(content=None, finish="stop", refusal=None, status=200, model="gpt-test-0601"):
    message = {"role": "assistant", "content": content, "refusal": refusal}
    body = {"id": "chatcmpl-1", "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 300}}  # fmt: skip
    return httpx.Response(status, json=body, headers={"x-request-id": "req_abc"})


def make(responses, **overrides):
    """A client whose HTTP calls are answered in order from `responses`."""
    requests = []
    queue = list(responses)

    def handler(request):
        requests.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleClient(settings(**overrides), http=http)
    client._sleep = lambda s: None
    return client, requests


# --- Factory and settings --------------------------------------------------------------------


def test_factory_picks_provider():
    assert isinstance(create_llm_client(Settings(_env_file=None)), AnthropicLLMClient)
    assert isinstance(create_llm_client(settings()), OpenAICompatibleClient)


def test_warns_when_model_left_at_anthropic_default():
    s = Settings(_env_file=None, llm_provider="openai_compatible")
    assert any("LLM_MODEL" in w for w in s.startup_warnings())
    assert not any("LLM_MODEL" in w for w in settings().startup_warnings())


def test_bad_provider_rejected():
    with pytest.raises(ValueError):
        Settings(_env_file=None, llm_provider="carrier-pigeon")


def test_chat_url():
    assert chat_url("https://api.openai.com/v1/") == "https://api.openai.com/v1/chat/completions"
    azure = "https://x.openai.azure.com/openai/deployments/d/chat/completions?api-version=2024"
    assert chat_url(azure) == azure


def test_strict_schema_inlines_refs_and_requires_everything():
    schema = strict_schema(LLMRecommendation.model_json_schema())
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["picks", "summary"]
    pick = schema["properties"]["picks"]["items"]
    assert pick["additionalProperties"] is False and "preference_match" in pick["required"]


# --- Requests --------------------------------------------------------------------------------


def test_happy_path_request_and_result():
    client, requests = make([completion(json.dumps(ANSWER))])
    result = client.rank('{"pick_count": 1}')
    assert result.recommendation.picks[0].restaurant_id == "r_1"
    assert (result.model, result.input_tokens, result.output_tokens) == ("gpt-test-0601", 1200, 300)
    assert result.request_id == "req_abc" and result.fallback_used is False
    sent = requests[0]
    assert str(sent.url) == "https://api.openai.com/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer sk-test"
    body = json.loads(sent.content)
    assert body["model"] == "gpt-test"
    assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert "max_tokens" not in body and "reasoning_effort" not in body


def test_json_object_mode_puts_schema_in_prompt():
    client, requests = make([completion(json.dumps(ANSWER))], llm_json_mode="json_object")
    client.rank("{}")
    body = json.loads(requests[0].content)
    assert body["response_format"] == {"type": "json_object"}
    assert '"picks"' in body["messages"][0]["content"]


def test_optional_parameters_and_azure_header():
    client, requests = make([completion(json.dumps(ANSWER))], llm_max_tokens=4000,
                            llm_send_effort=True, llm_effort="xhigh",
                            llm_auth_header="api-key")  # fmt: skip
    client.rank("{}")
    body = json.loads(requests[0].content)
    assert body["max_tokens"] == 4000 and body["reasoning_effort"] == "high"
    assert requests[0].headers["api-key"] == "sk-test"
    assert "authorization" not in requests[0].headers


def test_fenced_json_accepted():
    client, _ = make([completion("```json\n" + json.dumps(ANSWER) + "\n```")])
    assert client.rank("{}").recommendation.summary == "One good pick."


def test_local_server_needs_no_key():
    client, requests = make([completion(json.dumps(ANSWER))], llm_api_key=None,
                            llm_base_url="http://localhost:11434/v1")  # fmt: skip
    client.rank("{}")
    assert "authorization" not in requests[0].headers


def test_missing_key_for_remote_provider():  # LLM-40
    client, requests = make([], llm_api_key=None)
    with pytest.raises(LLMUnavailable) as err:
        client.rank("{}")
    assert err.value.reason == "no_credentials" and requests == []


# --- Failures --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "response, reason",
    [(httpx.Response(401, text="bad key"), "auth"),
     (httpx.Response(404, text="no such model"), "bad_request"),
     (completion("not json"), "invalid_output"),
     (completion(json.dumps({"picks": "oops"})), "invalid_output"),
     (completion(None), "invalid_output"),
     (completion(json.dumps(ANSWER)[:20], finish="length"), "truncated"),
     (completion(None, refusal="I can't help with that."), "refusal"),
     (completion(None, finish="content_filter"), "refusal"),
     (httpx.Response(200, text="<html>"), "invalid_output")],
)  # fmt: skip
def test_failures_map_to_reasons(response, reason):
    client, _ = make([response])
    with pytest.raises(LLMUnavailable) as err:
        client.rank("{}")
    assert err.value.reason == reason


def test_retries_then_succeeds():  # LLM-33, LLM-34, LLM-35
    client, requests = make([
        httpx.Response(429, headers={"retry-after": "1"}),
        httpx.ReadTimeout("slow"),
        completion(json.dumps(ANSWER)),
    ])  # fmt: skip
    assert client.rank("{}").recommendation.picks
    assert len(requests) == 3


@pytest.mark.parametrize(
    "failure, reason",
    [(httpx.Response(429), "rate_limited"), (httpx.Response(503), "api_error_503"),
     (httpx.ReadTimeout("slow"), "timeout"), (httpx.ConnectError("refused"), "connection")],
)  # fmt: skip
def test_gives_up_after_retries(failure, reason):
    client, requests = make([failure] * 3)  # llm_max_retries=2 -> 3 attempts
    with pytest.raises(LLMUnavailable) as err:
        client.rank("{}")
    assert err.value.reason == reason and len(requests) == 3


def test_judge_uses_configured_provider():
    from tests.eval.judge import Judge, JudgeVerdict

    verdict = {"picks": [{"restaurant_id": "r_1", "addresses_preferences": True, "q1_reason": "ok",
                          "helpfulness": 9, "q3_reason": "ok"}],
               "ranking": 4, "ranking_reason": "ok", "summary_quality": None,
               "summary_reason": "none"}  # fmt: skip
    client, requests = make([completion(json.dumps(verdict))])
    judge = Judge(settings(), model="judge-model", client=client)
    record = {"prefs": {}, "candidates": [],
              "response": {"recommendations": [], "relaxations": [], "summary": None}}  # fmt: skip
    data = judge.grade(record)
    assert data["picks"][0]["helpfulness"] == 5  # clamped to 1-5
    assert judge.model == "judge-model" and judge.provider == "openai_compatible"
    assert json.loads(requests[0].content)["response_format"]["json_schema"]["name"] == (
        JudgeVerdict.__name__
    )
