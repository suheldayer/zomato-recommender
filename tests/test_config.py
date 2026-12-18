import pytest
from pydantic import ValidationError

from recommender.config import Settings


@pytest.fixture
def clean_env(monkeypatch):
    """Ignore any developer .env and environment overrides."""
    for name in [
        "LLM_MODEL",
        "LLM_PROVIDER",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_JSON_MODE",
        "LLM_AUTH_HEADER",
        "LLM_MAX_TOKENS",
        "LLM_SEND_EFFORT",
        "LLM_EFFORT",
        "LLM_TIMEOUT_S",
        "LLM_MAX_RETRIES",
        "MAX_CANDIDATES",
        "BUDGET_LOW_MAX",
        "BUDGET_MEDIUM_MAX",
        "CACHE_TTL_S",
        "CACHE_MAX_ENTRIES",
        "LOG_FORMAT",
        "API_URL",
        "UI_TIMEOUT_S",
        "ANTHROPIC_API_KEY",
    ]:
        monkeypatch.delenv(name, raising=False)


def make(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_defaults(clean_env):
    s = make()
    assert s.llm_model == "claude-opus-5-5"
    assert s.llm_effort == "medium"
    assert s.llm_timeout_s == 60
    assert s.llm_max_retries == 2
    assert s.max_candidates == 25
    assert (s.budget_low_max, s.budget_medium_max) == (500, 1500)
    assert s.cache_ttl_s == 3600
    assert s.anthropic_api_key is None
    assert s.processed_dir.name == "processed"


def test_env_override(clean_env, monkeypatch):
    monkeypatch.setenv("LLM_EFFORT", "low")
    monkeypatch.setenv("MAX_CANDIDATES", "15")
    s = make()
    assert s.llm_effort == "low"
    assert s.max_candidates == 15


def test_invalid_effort_rejected(clean_env):  # edge case CFG-01
    with pytest.raises(ValidationError):
        make(llm_effort="extreme")


@pytest.mark.parametrize("low,medium", [(1500, 1500), (2000, 1500)])
def test_budget_order_enforced(clean_env, low, medium):  # edge case CFG-02
    with pytest.raises(ValidationError):
        make(budget_low_max=low, budget_medium_max=medium)


def test_negative_budget_rejected(clean_env):  # edge case CFG-02
    with pytest.raises(ValidationError):
        make(budget_low_max=-1)


def test_max_candidates_must_cover_top_k(clean_env):  # edge case CFG-03
    with pytest.raises(ValidationError):
        make(max_candidates=5)


def test_api_key_is_secret(clean_env):
    s = make(anthropic_api_key="sk-test")
    assert "sk-test" not in repr(s)  # edge case CFG-08: never print keys
    assert s.anthropic_api_key.get_secret_value() == "sk-test"


def test_ui_and_cache_defaults(clean_env):
    s = make()
    assert s.api_url == "http://localhost:8000"
    assert s.ui_timeout_s == 200
    assert s.cache_max_entries == 1000
    assert s.log_format == "json"


def test_worst_case_wait_warning(clean_env):
    assert make().llm_worst_case_s == 180
    assert make().startup_warnings() == []  # 180 s < 200 s
    warnings = make(llm_timeout_s=90).startup_warnings()  # 270 s >= 200 s
    assert len(warnings) == 1 and "UI_TIMEOUT_S" in warnings[0]


def test_bad_log_format_rejected(clean_env):
    with pytest.raises(ValidationError):
        make(log_format="xml")


def test_rate_limit_setting_is_validated():
    from recommender.config import Settings

    assert Settings(_env_file=None).rate_limit == "10/minute;100/day"
    assert Settings(_env_file=None, rate_limit=" 5/second ").rate_limit == "5/second"
    assert Settings(_env_file=None, rate_limit="").rate_limit == ""
    with pytest.raises(ValueError, match="RATE_LIMIT"):
        Settings(_env_file=None, rate_limit="ten a minute")
