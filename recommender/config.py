"""Application settings, loaded from environment variables and an optional `.env` file.

See architecture.md §8 for the meaning of each setting.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from limits import parse_many
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Largest number of results a user may request (UserPreferences.top_k upper bound).
MAX_TOP_K = 10

Effort = Literal["low", "medium", "high", "xhigh", "max"]
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider. "anthropic" uses the Anthropic SDK; "openai_compatible" talks to any
    # provider with an OpenAI-compatible Chat Completions API (OpenAI, Gemini, Mistral,
    # Groq, DeepSeek, OpenRouter, Azure OpenAI, Ollama, vLLM, ...).
    llm_provider: Literal["anthropic", "openai_compatible"] = "anthropic"
    llm_model: str = DEFAULT_ANTHROPIC_MODEL
    # Base URL for openai_compatible (default https://api.openai.com/v1), or a full
    # .../chat/completions URL. Optional for anthropic (a proxy or gateway).
    llm_base_url: str | None = None
    # Key for any provider. For anthropic, ANTHROPIC_API_KEY also works.
    llm_api_key: SecretStr | None = None
    # openai_compatible only:
    llm_json_mode: Literal["json_schema", "json_object"] = "json_schema"
    llm_auth_header: str = "Authorization"  # "api-key" for Azure OpenAI
    llm_max_tokens: int | None = Field(None, gt=0)  # unset: the provider's default
    llm_send_effort: bool = False  # send LLM_EFFORT as reasoning_effort (reasoning models)
    llm_effort: Effort = "medium"
    llm_timeout_s: float = Field(60, gt=0)
    # SDK retries per request. Worst-case wait ≈ timeout × (retries + 1); keep it below the
    # UI's timeout (edge-case.md LLM-33, CFG-07).
    llm_max_retries: int = Field(2, ge=0, le=5)

    # Retrieval
    max_candidates: int = Field(25, ge=MAX_TOP_K)

    # Budget bands, in ₹ for two people
    budget_low_max: int = Field(500, gt=0)
    budget_medium_max: int = Field(1500, gt=0)

    # Caching (0 turns the response cache off)
    cache_ttl_s: int = Field(3600, ge=0)
    cache_max_entries: int = Field(1000, ge=0)  # CACHE-06

    # LLM call cap: at most LLM_CALL_LIMIT calls in any LLM_CALL_WINDOW_H hours (0 = off).
    # Past the cap, results are ranked by rating with no LLM call (fallback "call_limit").
    llm_call_limit: int = Field(50, ge=0)
    llm_call_window_h: float = Field(12, gt=0)

    # Per-client rate limit on POST /recommendations, in `limits` syntax: several limits
    # separated by ";" (e.g. "10/minute;100/day"). Empty turns it off. Counted in memory.
    rate_limit: str = "10/minute;100/day"
    # Behind a proxy (Railway, Render...), take the client IP from the last X-Forwarded-For
    # entry, the one the proxy added. Leave off when the API is reached directly: then
    # the header is client-written and anyone could dodge the limit with it.
    trust_forwarded_for: bool = False
    # With trust_forwarded_for on: a header the proxy sets to the client's address, read
    # before X-Forwarded-For (Railway: "X-Real-IP"; its X-Forwarded-For ends with an
    # internal hop that changes per request). Only name a header the proxy overwrites.
    client_ip_header: str = ""

    # Logging: "json" (one JSON object per line) or "text" for local reading
    log_format: Literal["json", "text"] = "json"

    # API: browser origins allowed to call the API (API-08). Defaults: the React dev
    # server (web/, port 5173) and the Streamlit UI (8501). Production sets its own list.
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]

    # UI: where the Streamlit app finds the API, and how long it waits for an answer.
    # The wait must be longer than the worst-case LLM wait (UI-02, CFG-07).
    api_url: str = "http://localhost:8000"
    ui_timeout_s: float = Field(200, gt=0)

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"

    # Optional API key. The Anthropic SDK does not read `.env` itself, so a key set
    # there is passed to the client explicitly. Leave unset to use `ant auth login`.
    anthropic_api_key: SecretStr | None = None

    @field_validator("rate_limit")
    @classmethod
    def _check_rate_limit(cls, value: str) -> str:
        value = value.strip()
        if value:
            try:
                parse_many(value)
            except ValueError as exc:
                raise ValueError(
                    f"RATE_LIMIT {value!r} isn't valid; use e.g. '10/minute;100/day'"
                ) from exc
        return value

    @model_validator(mode="after")
    def _check_budget_order(self) -> "Settings":
        if self.budget_low_max >= self.budget_medium_max:
            raise ValueError(
                f"BUDGET_LOW_MAX ({self.budget_low_max}) must be less than "
                f"BUDGET_MEDIUM_MAX ({self.budget_medium_max})"
            )
        return self

    @property
    def llm_worst_case_s(self) -> float:
        """Longest a request can wait on the LLM: one timeout per attempt (LLM-33)."""
        return self.llm_timeout_s * (self.llm_max_retries + 1)

    def startup_warnings(self) -> list[str]:
        """Settings that are allowed but probably wrong (CFG-07)."""
        warnings = []
        if self.llm_provider != "anthropic" and self.llm_model == DEFAULT_ANTHROPIC_MODEL:
            warnings.append(
                f"LLM_PROVIDER={self.llm_provider} but LLM_MODEL is still the Anthropic default "
                f"({DEFAULT_ANTHROPIC_MODEL}). Set LLM_MODEL to the provider's model id."
            )
        if self.llm_worst_case_s >= self.ui_timeout_s:
            warnings.append(
                f"LLM_TIMEOUT_S x (LLM_MAX_RETRIES + 1) = {self.llm_worst_case_s:g}s is not "
                f"below UI_TIMEOUT_S = {self.ui_timeout_s:g}s; the UI may give up before the "
                "API answers. Lower LLM_MAX_RETRIES or LLM_TIMEOUT_S, or raise UI_TIMEOUT_S."
            )
        return warnings

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
