"""Pick the LLM client for `LLM_PROVIDER`."""

from __future__ import annotations

from recommender.config import Settings, get_settings
from recommender.llm.base import BaseLLMClient


def create_llm_client(settings: Settings | None = None) -> BaseLLMClient:
    settings = settings or get_settings()
    if settings.llm_provider == "anthropic":
        from recommender.llm.client import AnthropicLLMClient

        return AnthropicLLMClient(settings)
    if settings.llm_provider == "openai_compatible":
        from recommender.llm.openai_compatible import OpenAICompatibleClient

        return OpenAICompatibleClient(settings)
    raise ValueError(f"Unknown LLM_PROVIDER {settings.llm_provider!r}")  # pragma: no cover
