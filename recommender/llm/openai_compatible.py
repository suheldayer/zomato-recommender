"""Client for any provider with an OpenAI-compatible Chat Completions API.
`LLM_PROVIDER=openai_compatible`.

That covers OpenAI, Google Gemini, Mistral, Groq, DeepSeek, Together, Fireworks,
OpenRouter, Azure OpenAI, and local servers such as Ollama, vLLM and LM Studio. Plain
HTTP (httpx), so no vendor SDK is needed. Set:

    LLM_PROVIDER=openai_compatible
    LLM_BASE_URL=https://api.openai.com/v1      # the provider's OpenAI-compatible base URL
    LLM_MODEL=<the provider's model id>
    LLM_API_KEY=<key>                           # not needed for a local server

Structured output uses `response_format` JSON schema by default
(`LLM_JSON_MODE=json_schema`). For providers that only support JSON mode, set
`LLM_JSON_MODE=json_object`: the schema is then put in the system prompt and the reply is
checked against it here. Either way the reply is validated with pydantic, and the service
repairs or replaces bad picks.
"""

from __future__ import annotations

import copy
import json
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from recommender.config import Settings
from recommender.llm.base import BaseLLMClient, LLMUnavailable, StructuredResult, T, log

LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "host.docker.internal"}
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}
MAX_BACKOFF_S = 8.0
EFFORT_MAP = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def strict_schema(schema: dict) -> dict:
    """A JSON schema most providers accept in strict mode.

    `$ref`s are inlined (some providers reject `$defs`), every object forbids extra keys,
    and every property is required.
    """
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            node = {
                k: walk(v)
                for k, v in node.items()
                if k != "$defs" and not (k == "title" and isinstance(v, str))
            }
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            return node
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return walk(schema)


def chat_url(base_url: str) -> str:
    """`<base>/chat/completions`, or the URL as given if it's already a full endpoint
    (e.g. Azure OpenAI, which needs `?api-version=...`)."""
    if "/chat/completions" in base_url:
        return base_url
    return base_url.rstrip("/") + "/chat/completions"


def _is_local(url: str) -> bool:
    return (urlparse(url).hostname or "") in LOCAL_HOSTS


def _message_text(content: Any) -> str:
    """Message content as text (a string, or a list of content parts)."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


class OpenAICompatibleClient(BaseLLMClient):
    provider = "openai_compatible"

    def __init__(self, settings: Settings | None = None, http: httpx.Client | None = None):
        super().__init__(settings)
        self._url = chat_url(self._settings.llm_base_url or "https://api.openai.com/v1")
        self._http = http or httpx.Client(timeout=self._settings.llm_timeout_s)
        self._sleep = time.sleep  # replaced in tests

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = self._settings.llm_api_key
        if key is not None:
            name = self._settings.llm_auth_header
            value = key.get_secret_value()
            headers[name] = f"Bearer {value}" if name.lower() == "authorization" else value
        return headers

    def _body(self, system: str, user: str, schema: type[T]) -> dict:
        json_schema = strict_schema(schema.model_json_schema())
        mode = self._settings.llm_json_mode
        if mode == "json_schema":
            response_format = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": json_schema, "strict": True},
            }
        else:  # json_object: the schema goes in the prompt instead
            system += (
                "\n\nReply with only one JSON object, no other text, matching this JSON "
                f"schema:\n{json.dumps(json_schema, separators=(',', ':'))}"
            )
            response_format = {"type": "json_object"}
        body: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": response_format,
        }
        if self._settings.llm_max_tokens:
            body["max_tokens"] = self._settings.llm_max_tokens
        if self._settings.llm_send_effort:  # only reasoning models accept this
            body["reasoning_effort"] = EFFORT_MAP[self._settings.llm_effort]
        return body

    def _post(self, body: dict) -> httpx.Response:
        """POST with retries on timeouts, connection errors, 429 and 5xx (LLM-33 to LLM-38)."""
        attempts = self._settings.llm_max_retries + 1
        for attempt in range(attempts):
            last = attempt == attempts - 1
            try:
                response = self._http.post(self._url, json=body, headers=self._headers())
            except httpx.TimeoutException as exc:
                if last:
                    log.warning("LLM timed out after retries")
                    raise LLMUnavailable("timeout", str(exc)) from exc
            except httpx.HTTPError as exc:
                if last:
                    log.warning("LLM connection failed: %s", exc)
                    raise LLMUnavailable("connection", str(exc)) from exc
            else:
                if response.status_code not in RETRY_STATUSES or last:
                    return response
                retry_after = response.headers.get("retry-after", "")
                if retry_after.replace(".", "", 1).isdigit():
                    self._sleep(min(float(retry_after), MAX_BACKOFF_S))
                    continue
            self._sleep(min(0.5 * 2**attempt, MAX_BACKOFF_S))
        raise AssertionError("unreachable")  # pragma: no cover

    def parse(self, system: str, user: str, schema: type[T]) -> StructuredResult[T]:
        if self._settings.llm_api_key is None and not _is_local(self._url):  # LLM-40
            log.error("No LLM credentials configured: set LLM_API_KEY")
            raise LLMUnavailable("no_credentials", "LLM_API_KEY is not set")

        started = time.perf_counter()
        response = self._post(self._body(system, user, schema))
        status = response.status_code
        if status != 200:
            detail = response.text[:500]
            if status in (401, 403):  # LLM-36
                log.error("LLM credentials rejected (%s): %s", status, detail)
                raise LLMUnavailable("auth", detail)
            if status in (400, 404, 422):  # LLM-37, CFG-05: model name, parameters
                log.error("LLM request rejected (%s), check model and LLM_JSON_MODE: %s",
                          status, detail)  # fmt: skip
                raise LLMUnavailable("bad_request", detail)
            if status == 429:  # LLM-34
                log.warning("LLM rate limited after retries")
                raise LLMUnavailable("rate_limited", detail)
            log.warning("LLM API error %s: %s", status, detail)  # LLM-35
            raise LLMUnavailable(f"api_error_{status}", detail)

        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMUnavailable("invalid_output", "unexpected response shape") from exc
        usage = data.get("usage") or {}
        finish = choice.get("finish_reason")
        text = _message_text(message.get("content")).strip()

        parsed = None
        if finish not in ("length", "content_filter") and not message.get("refusal") and text:
            fenced = _FENCE.match(text)  # some models wrap JSON in ``` fences
            try:
                parsed = schema.model_validate_json(fenced.group(1) if fenced else text)
            except ValidationError as exc:  # LLM-32
                log.warning("LLM output didn't match the schema: %s", exc)
        result = StructuredResult(
            parsed=parsed,
            model=data.get("model") or self._settings.llm_model,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=round(time.perf_counter() - started, 2),
            request_id=response.headers.get("x-request-id") or data.get("id"),
        )
        self._log_call(result, finish)

        if message.get("refusal") or finish == "content_filter":  # LLM-30
            raise LLMUnavailable("refusal", str(message.get("refusal") or finish))
        if finish == "length":  # LLM-31
            raise LLMUnavailable("truncated", "hit the output token limit")
        if parsed is None:  # LLM-32
            raise LLMUnavailable("invalid_output", f"finish_reason={finish}")
        return result
