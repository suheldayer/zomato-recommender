"""What every LLM provider client must offer (architecture.md §4.6).

A provider client implements `parse(system, user, schema)`: send one request and return
the reply parsed into the pydantic `schema`. `rank(payload)` is built on top of it and is
the same for every provider. Any failure the service can recover from raises
LLMUnavailable, so the service can fall back to the deterministic ranking.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel

from recommender.config import Settings, get_settings
from recommender.llm.prompt import PROMPT_VERSION, SYSTEM_PROMPT
from recommender.llm.schemas import LLMRecommendation

log = logging.getLogger("recommender.llm")

T = TypeVar("T", bound=BaseModel)


class LLMUnavailable(Exception):
    """The LLM couldn't produce a usable answer. `reason` is a short machine-readable code.

    Reasons: no_credentials, auth, bad_request, rate_limited, timeout, connection,
    api_error_<status>, refusal, truncated, invalid_output.
    """

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass
class StructuredResult(Generic[T]):
    parsed: T
    model: str  # the model that actually answered (may differ after a fallback, LLM-39)
    input_tokens: int
    output_tokens: int
    latency_s: float
    request_id: str | None
    fallback_used: bool = False  # Anthropic server-side fallback to another model


@dataclass
class LLMResult:
    recommendation: LLMRecommendation
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    request_id: str | None
    fallback_used: bool
    prompt_version: str = PROMPT_VERSION


class BaseLLMClient(ABC):
    provider: str = "base"

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()

    @property
    def model(self) -> str:
        return self._settings.llm_model

    @abstractmethod
    def parse(self, system: str, user: str, schema: type[T]) -> StructuredResult[T]:
        """One request; the reply parsed into `schema`, or LLMUnavailable."""

    def rank(self, payload: str) -> LLMResult:
        """Rank the candidates in `payload` (built by prompt.build_payload)."""
        result = self.parse(SYSTEM_PROMPT, payload, LLMRecommendation)
        return LLMResult(
            recommendation=result.parsed,
            model=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_s=result.latency_s,
            request_id=result.request_id,
            fallback_used=result.fallback_used,
        )

    def _log_call(self, result: StructuredResult, finish: str | None) -> None:
        log.info(
            "LLM call provider=%s model=%s prompt=%s finish=%s in=%d out=%d latency=%.2fs "
            "fallback=%s request_id=%s",
            self.provider,
            result.model,
            PROMPT_VERSION,
            finish,
            result.input_tokens,
            result.output_tokens,
            result.latency_s,
            result.fallback_used,
            result.request_id,
        )
