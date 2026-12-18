"""UI tests: display helpers, the API client's error handling, and the Streamlit page
run headless with AppTest against a fake API. IDs refer to edge-case.md §8."""

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import api_client
from ui.api_client import ApiClient, ApiError
from ui.view import (
    build_request,
    cost_text,
    empty_tips,
    fallback_note,
    md_escape,
    rating_text,
    source_label,
    votes_text,
)

APP = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")


# --- Display helpers -------------------------------------------------------------------------


def test_rating_and_votes_text():  # UI-13, UI-18
    assert rating_text(4.3, 1520, False) == "★ 4.3 · 1,520 votes"
    assert rating_text(4.0, 1, False) == "★ 4.0 · 1 vote"
    assert rating_text(None, 0, True) == "New, not yet rated"
    assert rating_text(None, 0, False) == "No rating yet"
    assert votes_text(0) == "0 votes"


def test_cost_text():  # UI-14, UI-17
    assert cost_text(1200) == "₹1,200 for two"
    assert cost_text(120000) == "₹1,20,000 for two"
    assert cost_text(None) == "Cost not listed"


def test_labels_and_notes():  # UI-21
    assert source_label(True) == "AI-generated" and source_label(False) == "Ranked by rating"
    assert fallback_note(None) is None
    assert "credentials" in fallback_note("no_credentials")
    assert "ranked by rating" in fallback_note("something_new")


@pytest.mark.parametrize(
    "text",
    ["**bold**", "[click](http://evil.example)", "<script>alert(1)</script>", "$x$ :red[hi]",
     "# Heading", "`code`"],
)  # fmt: skip
def test_md_escape_neutralizes_markup(text):  # UI-30, SEC-03
    escaped = md_escape(text)
    for ch in "*[]()<>$:#`":
        assert f"{ch}" not in escaped.replace(f"\\{ch}", "")


def test_md_escape_handles_none_and_whitespace():
    assert md_escape(None) == ""
    assert md_escape("  Café \n Noir ") == "Café Noir"


def test_empty_tips_follow_the_filters():  # UI-10
    assert empty_tips({"min_rating": 0}) == ["Try a nearby or larger neighborhood."]
    tips = empty_tips({"min_rating": 4, "budget": "low", "cuisines": ["Thai"], "book_table": True,
                       "additional_preferences": "cafe"})  # fmt: skip
    assert len(tips) == 6


def test_build_request_unticked_toggles_mean_any():
    body = build_request(location="HSR", budget=None, cuisines=[], min_rating=3.5,
                         additional_preferences="  quiet ", online_order=False, book_table=True,
                         top_k=5)  # fmt: skip
    assert body["online_order"] is None and body["book_table"] is True
    assert body["additional_preferences"] == "quiet"


# --- API client --------------------------------------------------------------------------------


def fake_http(monkeypatch, response=None, exc=None):
    def request(method, url, **kwargs):
        if exc:
            raise exc
        return response

    monkeypatch.setattr(api_client.httpx, "request", request)


def response(status, json=None, headers=None):
    return httpx.Response(status, json=json, headers=headers or {})


def test_client_422_with_suggestions(monkeypatch):  # UI-05
    detail = [{"loc": ["body", "location"], "msg": "Unknown location 'Indranagar'.",
               "suggestions": ["Indiranagar"]}]  # fmt: skip
    fake_http(monkeypatch, response(422, {"detail": detail}))
    with pytest.raises(ApiError) as err:
        ApiClient("http://api", 5).recommend({})
    assert err.value.kind == "invalid" and err.value.field_name == "location"
    assert err.value.suggestions == ["Indiranagar"]


def test_client_429_says_when_to_retry(monkeypatch):
    fake_http(monkeypatch, response(429, {"detail": "x"}, {"Retry-After": "42"}))
    with pytest.raises(ApiError) as err:
        ApiClient("http://api", 5).recommend({})
    assert err.value.kind == "rate_limited"
    assert err.value.message == "Too many searches. Try again in 42 seconds."


def test_client_500_keeps_request_id(monkeypatch):  # UI-06
    fake_http(monkeypatch, response(500, {"detail": "x", "request_id": "abc"}))
    with pytest.raises(ApiError) as err:
        ApiClient("http://api", 5).recommend({})
    assert err.value.kind == "server" and err.value.request_id == "abc"


def test_client_unreachable_and_timeout(monkeypatch):  # UI-01, UI-02
    fake_http(monkeypatch, exc=httpx.ConnectError("refused"))
    with pytest.raises(ApiError) as err:
        ApiClient("http://api/", 5).get_meta()
    assert err.value.kind == "unreachable" and "http://api" in str(err.value)
    fake_http(monkeypatch, exc=httpx.ReadTimeout("slow"))
    with pytest.raises(ApiError) as err:
        ApiClient("http://api", 5).get_meta()
    assert err.value.kind == "timeout"


def test_client_non_json_error(monkeypatch):
    fake_http(monkeypatch, httpx.Response(502, text="Bad gateway"))
    with pytest.raises(ApiError) as err:
        ApiClient("http://api", 5).get_meta()
    assert err.value.kind == "server"


# --- The page, headless -------------------------------------------------------------------------

META = {
    "locations": ["HSR", "Indiranagar"],
    "cuisines": ["Chinese", "Italian"],
    "rest_types": ["Cafe"],
    "budgets": [
        {"value": "low", "label": "low (up to ₹500)"},
        {"value": "medium", "label": "medium (₹501–₹1,500)"},
        {"value": "high", "label": "high (above ₹1,500)"},
    ],  # fmt: skip
    "max_top_k": 10,
    "max_cuisines": 10,
    "max_additional_preferences_chars": 300,
    "snapshot_note": "Test snapshot",
    "dataset_version": "t",
}


def card(rank, name, ai=True, **overrides):
    return {"rank": rank, "restaurant_id": f"r_{rank}", "name": name, "cuisines": ["Italian"],
            "rating": 4.5, "is_new": False, "votes": 1520, "cost_for_two": 1200,
            "location": "Indiranagar", "rest_type": "Casual Dining",
            "url": "https://www.zomato.com/bangalore/x", "explanation": f"Why {name}.",
            "ai_generated": ai, "preference_match": [], **overrides}  # fmt: skip


RESPONSE = {
    "recommendations": [card(1, "Toit"), card(2, "**Bold** Bistro", ai=False, rating=None,
                                              is_new=True, cost_for_two=None, url=None)],
    "summary": "Toit is the standout.",
    "relaxations": ["Only 1 restaurant matched your budget, so nearby bands are included."],
    "message": "Only 2 restaurants match these preferences.",
    "candidate_count": 2, "model": "claude-opus-5-5", "fallback_reason": None,
    "prompt_version": "v1", "cached": False,
}  # fmt: skip


@pytest.fixture
def fake_api(monkeypatch):
    calls = []
    state = {"meta": META, "response": RESPONSE}

    def get_meta(self):
        if isinstance(state["meta"], Exception):
            raise state["meta"]
        return state["meta"]

    def recommend(self, body):
        calls.append(body)
        if isinstance(state["response"], Exception):
            raise state["response"]
        return state["response"]

    monkeypatch.setattr(ApiClient, "get_meta", get_meta)
    monkeypatch.setattr(ApiClient, "recommend", recommend)
    return state, calls


def run_app():
    at = AppTest.from_file(APP, default_timeout=10)
    at.run()
    return at


def search(at, location="Indiranagar"):
    if location:
        at.selectbox(key="location").set_value(location)
    at.button[0].click()
    at.run()
    return at


def all_markdown(at):
    return "\n".join(m.value for m in at.markdown)


def plain(text):
    """Markdown source with the escaping backslashes removed (what the user reads)."""
    return text.replace("\\", "")


def test_api_down_shows_retry_not_form(fake_api):  # UI-01
    state, _ = fake_api
    state["meta"] = ApiError("Can't reach the recommendation API at http://x.", "unreachable")
    at = run_app()
    assert not at.exception
    assert "Can't reach" in at.error[0].value
    assert [b.label for b in at.button] == ["Retry"]
    assert len(at.selectbox) == 0


def test_form_to_cards(fake_api):
    _, calls = fake_api
    at = run_app()
    assert not at.exception and at.info  # the "choose preferences" hint
    search(at)
    assert not at.exception
    assert calls and calls[0]["location"] == "Indiranagar" and calls[0]["top_k"] == 5
    text = all_markdown(at)
    assert "Toit" in text and "\\*\\*Bold\\*\\* Bistro" in text  # UI-30: shown literally
    shown = plain(text)
    assert "★ 4.5 · 1,520 votes" in shown and "₹1,200 for two" in shown
    assert "New, not yet rated" in shown and "Cost not listed" in shown  # UI-13, UI-14
    assert "Why Toit." in shown and "Toit is the standout." in shown
    assert any("loosened" in w.value for w in at.warning)  # UI-12
    assert any("Only 2 restaurants" in i.value for i in at.info)  # UI-11
    # Both labels shown (UI-21); a link only where there's a URL (UI-16)
    page = str(at)
    assert "AI-generated" in page and "Ranked by rating" in page
    assert "Test snapshot" in at.caption[-1].value


def test_missing_location_blocks_search(fake_api):
    _, calls = fake_api
    at = search(run_app(), location=None)
    assert not calls and at.error[0].value == "Choose a neighborhood first."


def test_empty_results_show_tips(fake_api):  # UI-10
    state, _ = fake_api
    state["response"] = {**RESPONSE, "recommendations": [], "summary": None, "relaxations": [],
                         "message": "No restaurants match these preferences."}  # fmt: skip
    at = search(run_app())
    text = "\n".join(i.value for i in at.info)
    assert "No restaurants match" in text and "Lower the minimum rating" in text


def test_fallback_and_no_summary(fake_api):  # UI-20
    state, _ = fake_api
    state["response"] = {**RESPONSE, "summary": None, "relaxations": [], "message": None,
                         "fallback_reason": "no_credentials", "model": None}  # fmt: skip
    at = search(run_app())
    assert "AI summary" not in all_markdown(at)
    assert any("credentials" in i.value for i in at.info)


def test_invalid_input_shows_suggestions(fake_api):  # UI-05
    state, _ = fake_api
    state["response"] = ApiError("Unknown cuisine 'Itallian'.", "invalid", 422,
                                 field_name="cuisines", suggestions=["Italian"])  # fmt: skip
    at = search(run_app())
    assert "Did you mean: Italian" in at.error[0].value


def test_server_error_shows_request_id(fake_api):  # UI-06
    state, _ = fake_api
    state["response"] = ApiError("boom", "server", 500, request_id="req42")
    at = search(run_app())
    assert "req42" in at.error[0].value and "boom" not in at.error[0].value
