"""API tests with FastAPI's TestClient, fixture data and a fake LLM. IDs refer to edge-case.md."""

import pytest
from fastapi.testclient import TestClient

from api.main import MAX_BODY_BYTES, create_app
from recommender.llm.client import LLMResult, LLMUnavailable
from recommender.llm.schemas import LLMRecommendation, RankedPick
from recommender.service import RecommendationService

BODY = {"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"],
        "min_rating": 4.0, "top_k": 3}  # fmt: skip


class FakeLLM:
    def __init__(self, error=None):
        self.error, self.calls = error, 0

    def rank(self, payload):
        self.calls += 1
        if self.error:
            raise self.error
        answer = LLMRecommendation(
            picks=[
                RankedPick(
                    restaurant_id="r_it02",
                    rank=1,
                    explanation="Beta fits.",
                    preference_match=["Italian"],
                )
            ],  # fmt: skip
            summary="Beta is the pick.",
        )
        return LLMResult(answer, "claude-opus-5-5", 10, 10, 0.1, "req", False)


@pytest.fixture
def make_client(repo, settings):
    def _make(llm=None, **overrides):
        app_settings = settings.model_copy(update=overrides)
        service = RecommendationService(repo, llm or FakeLLM(), app_settings)
        return TestClient(create_app(service=service, settings=app_settings))

    return _make


@pytest.fixture
def client(make_client):
    with make_client() as c:
        yield c


# --- /health and /meta -----------------------------------------------------------------------


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["dataset_loaded"] is True
    assert body["restaurant_count"] == 20 and body["dataset_version"] == "test"
    assert body["llm"] == "unknown" and body["model"] == "claude-opus-5-5"
    assert body["llm_calls_used"] == 0 and body["llm_limit_resets_in_s"] is None
    assert body["llm_call_limit"] == 50 and body["llm_call_window_h"] == 12


def test_health_reports_misconfigured_llm(make_client):  # LLM-36
    with make_client(FakeLLM(error=LLMUnavailable("no_credentials"))) as c:
        c.post("/recommendations", json=BODY)
        body = c.get("/health").json()
    assert body["llm"] == "misconfigured" and body["llm_last_error"] == "no_credentials"


def test_meta(client):
    body = client.get("/meta").json()
    assert "Indiranagar" in body["locations"] and "Italian" in body["cuisines"]
    budgets = {b["value"]: b for b in body["budgets"]}
    assert budgets["low"] == {"value": "low", "label": "low (up to ₹500)", "min_cost": None,
                              "max_cost": 500}  # fmt: skip
    assert budgets["medium"]["min_cost"] == 501 and budgets["high"]["min_cost"] == 1501
    assert body["max_top_k"] == 10 and body["max_additional_preferences_chars"] == 300
    assert body["snapshot_note"] == "Test snapshot"


# --- /recommendations ------------------------------------------------------------------------


def test_recommendations_happy_path(client):
    response = client.post("/recommendations", json=BODY)
    assert response.status_code == 200
    body = response.json()
    assert [r["restaurant_id"] for r in body["recommendations"]] == ["r_it02", "r_it01", "r_cf01"]
    first = body["recommendations"][0]
    assert first["name"] == "Beta Pizzeria" and first["rating"] == 4.4
    assert first["cost_for_two"] == 1200 and first["cuisines"] == ["Italian", "Pizza"]
    assert first["explanation"] == "Beta fits." and first["ai_generated"] is True
    assert body["summary"] == "Beta is the pick." and body["model"] == "claude-opus-5-5"
    assert response.headers["X-Request-ID"]


def test_recommendations_fallback_is_200(make_client):  # API-05
    with make_client(FakeLLM(error=LLMUnavailable("timeout"))) as c:
        body = c.post("/recommendations", json=BODY).json()
    assert len(body["recommendations"]) == 3
    assert body["fallback_reason"] == "timeout" and body["summary"] is None


def test_empty_result(client):  # RET-23
    body = client.post("/recommendations", json={"location": "Ulsoor", "cuisines": ["Sushi"],
                                                 "min_rating": 4.5}).json()  # fmt: skip
    assert body["recommendations"] == [] and "No restaurants match" in body["message"]


def test_unknown_location_422_with_suggestions(client):  # IN-03, API-10
    response = client.post("/recommendations", json={**BODY, "location": "Indranagar"})
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "location"] and error["type"] == "invalid_preference"
    assert "Indiranagar" in error["suggestions"]


def test_city_name_422(client):  # IN-04
    response = client.post("/recommendations", json={**BODY, "location": "Bangalore"})
    assert response.status_code == 422 and "city" in response.json()["detail"][0]["msg"]


def test_unknown_cuisine_422(client):  # IN-12
    response = client.post("/recommendations", json={**BODY, "cuisines": ["Italien"]})
    (error,) = response.json()["detail"]
    assert response.status_code == 422 and error["loc"] == ["body", "cuisines"]
    assert "Italian" in error["suggestions"]


@pytest.mark.parametrize(
    "change",
    [{"location": None}, {"budget": "cheap"}, {"min_rating": 6}, {"top_k": 0},
     {"additional_preferences": "x" * 301}, {"cuisines": "Italian"}],
)  # fmt: skip
def test_validation_errors_422(client, change):  # IN-01, IN-21, IN-30, IN-40, IN-51
    body = {**BODY, **change}
    if change.get("location", "") is None:
        del body["location"]
    assert client.post("/recommendations", json=body).status_code == 422


def test_malformed_json_422(client):  # API-01
    response = client.post("/recommendations", content="{not json",
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert response.status_code == 422


def test_unknown_fields_ignored(client):  # IN-60
    assert client.post("/recommendations", json={**BODY, "colour": "blue"}).status_code == 200


def test_body_too_large_413(client):  # API-03
    response = client.post("/recommendations", content="x" * (MAX_BODY_BYTES + 1),
                           headers={"Content-Type": "application/json"})  # fmt: skip
    assert response.status_code == 413


def test_unexpected_error_500_without_details(make_client):  # SVC-07, API-07
    with make_client(FakeLLM(error=RuntimeError("secret stack detail"))) as c:
        response = c.post("/recommendations", json=BODY, headers={"X-Request-ID": "abc123"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error.", "request_id": "abc123"}
    assert "secret" not in response.text


def test_cors_allows_ui_origin_only(client):  # API-08
    ok = client.options("/recommendations", headers={
        "Origin": "http://localhost:8501", "Access-Control-Request-Method": "POST"})  # fmt: skip
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"
    bad = client.options("/recommendations", headers={
        "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})  # fmt: skip
    assert "access-control-allow-origin" not in bad.headers


def test_docs_list_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/meta", "/recommendations"} <= set(paths)


# --- Phase 8: cache, request IDs and logging --------------------------------------------------


def test_repeat_request_is_cached(client):
    body = {"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"]}
    first = client.post("/recommendations", json=body).json()
    second = client.post("/recommendations", json=body).json()
    assert first["cached"] is False and second["cached"] is True
    health = client.get("/health").json()
    assert health["cache_entries"] == 1 and health["cache_hits"] == 1


def test_bad_request_id_replaced(client):
    response = client.get("/health", headers={"X-Request-ID": "x" * 200})
    assert len(response.headers["X-Request-ID"]) == 12


def test_access_log_line(client, caplog):
    import logging

    with caplog.at_level(logging.INFO, logger="recommender.access"):
        client.get("/health", headers={"X-Request-ID": "req-1"})
    fields = [r.fields for r in caplog.records if r.name == "recommender.access"]
    assert fields and fields[-1]["request_id"] == "req-1" and fields[-1]["status"] == 200
    assert fields[-1]["path"] == "/health" and fields[-1]["duration_ms"] >= 0


# --- Rate limit (deployment-plan.md §8.3) -----------------------------------------------------


def test_rate_limit_returns_429_with_retry_after(make_client):
    with make_client(rate_limit="3/minute") as c:
        for _ in range(3):
            ok = c.post("/recommendations", json=BODY)
            assert ok.status_code == 200
        assert ok.headers["X-RateLimit-Remaining"] == "0"
        blocked = c.post("/recommendations", json=BODY)
        assert blocked.status_code == 429
        assert blocked.json() == {
            "detail": "Too many searches. Please wait a moment and try again."
        }
        assert 0 < int(blocked.headers["Retry-After"]) <= 60
        assert blocked.headers["X-Request-ID"]
        # Only /recommendations is limited
        assert c.get("/meta").status_code == 200 and c.get("/health").status_code == 200


def test_default_rate_limit_is_10_per_minute(client):
    codes = [client.post("/recommendations", json=BODY).status_code for _ in range(11)]
    assert codes == [200] * 10 + [429]


def test_rate_limit_off_when_empty(make_client):
    with make_client(rate_limit="") as c:
        assert all(c.post("/recommendations", json=BODY).status_code == 200 for _ in range(15))


def test_rate_limit_is_per_client_behind_a_proxy(make_client):
    with make_client(rate_limit="1/minute", trust_forwarded_for=True) as c:

        def post(xff):
            return c.post("/recommendations", json=BODY, headers={"X-Forwarded-For": xff})

        assert post("1.1.1.1").status_code == 200
        assert post("2.2.2.2").status_code == 200  # another client
        assert post("1.1.1.1").status_code == 429
        # A client can't dodge it by writing its own entry: the proxy's (last) one counts
        assert post("9.9.9.9, 1.1.1.1").status_code == 429


def test_client_ip_header_wins_behind_a_proxy(make_client):
    # Railway: X-Real-IP is the client; X-Forwarded-For ends with a changing internal hop
    with make_client(
        rate_limit="1/minute", trust_forwarded_for=True, client_ip_header="X-Real-IP"
    ) as c:

        def post(real_ip, hop):
            headers = {"X-Real-IP": real_ip, "X-Forwarded-For": f"{real_ip}, {hop}"}
            return c.post("/recommendations", json=BODY, headers=headers)

        assert post("1.1.1.1", "10.0.0.1").status_code == 200
        assert post("1.1.1.1", "10.0.0.2").status_code == 429  # new hop, same client
        assert post("2.2.2.2", "10.0.0.1").status_code == 200  # another client
        # Header missing: falls back to the last X-Forwarded-For entry
        no_header = {"X-Forwarded-For": "3.3.3.3"}
        assert c.post("/recommendations", json=BODY, headers=no_header).status_code == 200
        assert c.post("/recommendations", json=BODY, headers=no_header).status_code == 429


def test_client_ip_header_ignored_unless_trusted(make_client):
    with make_client(rate_limit="1/minute", client_ip_header="X-Real-IP") as c:
        assert c.post("/recommendations", json=BODY,
                      headers={"X-Real-IP": "1.1.1.1"}).status_code == 200  # fmt: skip
        assert c.post("/recommendations", json=BODY,
                      headers={"X-Real-IP": "2.2.2.2"}).status_code == 429  # fmt: skip


def test_forwarded_for_ignored_unless_trusted(make_client):
    with make_client(rate_limit="1/minute") as c:
        assert c.post("/recommendations", json=BODY,
                      headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200  # fmt: skip
        assert c.post("/recommendations", json=BODY,
                      headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429  # fmt: skip


def test_cors_exposes_retry_after(client):
    response = client.options(
        "/recommendations",
        headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "POST"},
    )
    assert response.status_code == 200
    simple = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert "retry-after" in simple.headers["access-control-expose-headers"].lower()
