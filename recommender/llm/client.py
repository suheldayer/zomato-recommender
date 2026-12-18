"""Anthropic (Claude) provider client (architecture.md §4.6). `LLM_PROVIDER=anthropic`.

Uses the Anthropic SDK's structured output, the `effort` setting, and server-side model
fallback on refusals. Edge-case IDs refer to edge-case.md.
"""

from __future__ import annotations

import time

import anthropic
from pydantic import ValidationError

from recommender.config import Settings
from recommender.llm.base import (
    BaseLLMClient,
    LLMResult,
    LLMUnavailable,
    StructuredResult,
    T,
    log,
)

__all__ = ["AnthropicLLMClient", "LLMClient", "LLMResult", "LLMUnavailable"]

MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicLLMClient(BaseLLMClient):
    provider = "anthropic"

    def __init__(self, settings: Settings | None = None, client: anthropic.Anthropic | None = None):
        super().__init__(settings)
        if client is None:
            key = self._settings.anthropic_api_key or self._settings.llm_api_key
            client = anthropic.Anthropic(
                # None lets the SDK find credentials itself (ANTHROPIC_API_KEY, `ant auth login`)
                api_key=key.get_secret_value() if key else None,
                base_url=self._settings.llm_base_url or None,
                timeout=self._settings.llm_timeout_s,
                max_retries=self._settings.llm_max_retries,
            )
        self._client = client

    def parse(self, system: str, user: str, schema: type[T]) -> StructuredResult[T]:
        started = time.perf_counter()
        try:
            response = self._client.beta.messages.parse(
                model=self._settings.llm_model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": self._settings.llm_effort},
                # On a refusal, the API retries the request on a fallback model (LLM-30)
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        # Most specific first. Auth and bad-request errors are config or code bugs: log
        # them as errors so they're noticed, but still let the service fall back.
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:  # LLM-36
            log.error("LLM credentials rejected: %s", exc)
            raise LLMUnavailable("auth", str(exc)) from exc
        except (anthropic.BadRequestError, anthropic.NotFoundError) as exc:  # LLM-37, CFG-05
            log.error("LLM request rejected (check model and parameters): %s", exc)
            raise LLMUnavailable("bad_request", str(exc)) from exc
        except anthropic.RateLimitError as exc:  # LLM-34
            log.warning("LLM rate limited after retries: %s", exc)
            raise LLMUnavailable("rate_limited", str(exc)) from exc
        except anthropic.APITimeoutError as exc:  # LLM-33
            log.warning("LLM timed out after retries")
            raise LLMUnavailable("timeout", str(exc)) from exc
        except anthropic.APIConnectionError as exc:  # LLM-38
            log.warning("LLM connection failed: %s", exc)
            raise LLMUnavailable("connection", str(exc)) from exc
        except anthropic.APIStatusError as exc:  # LLM-35 (5xx, overloaded, other)
            log.warning("LLM API error %s: %s", exc.status_code, exc)
            raise LLMUnavailable(f"api_error_{exc.status_code}", str(exc)) from exc
        except ValidationError as exc:  # LLM-32
            log.warning("LLM output didn't match the schema: %s", exc)
            raise LLMUnavailable("invalid_output", str(exc)) from exc
        except TypeError as exc:  # LLM-40: the SDK raises TypeError when no credentials exist
            if "authentication" not in str(exc).lower():
                raise
            log.error(
                "No LLM credentials configured: run `ant auth login` or set ANTHROPIC_API_KEY"
            )
            raise LLMUnavailable("no_credentials", str(exc)) from exc

        usage = getattr(response, "usage", None)
        iterations = getattr(usage, "iterations", None) or []
        parsed = getattr(response, "parsed_output", None)
        result = StructuredResult(
            parsed=parsed,
            model=getattr(response, "model", self._settings.llm_model),
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            latency_s=round(time.perf_counter() - started, 2),
            request_id=getattr(response, "_request_id", None),
            fallback_used=any(getattr(i, "type", None) == "fallback_message" for i in iterations),
        )
        self._log_call(result, response.stop_reason)

        if response.stop_reason == "refusal":  # LLM-30: every model in the chain refused
            details = getattr(response, "stop_details", None)
            raise LLMUnavailable("refusal", f"category={getattr(details, 'category', None)}")
        if response.stop_reason == "max_tokens":  # LLM-31
            raise LLMUnavailable("truncated", f"hit max_tokens={MAX_TOKENS}")
        if parsed is None:  # LLM-32
            raise LLMUnavailable("invalid_output", f"stop_reason={response.stop_reason}")
        return result


# The default client before providers were pluggable; kept for existing imports.
LLMClient = AnthropicLLMClient
