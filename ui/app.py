"""Streamlit UI for the restaurant recommender (architecture.md §4.10).

Run the API first (`make api`), then:  streamlit run ui/app.py

The UI talks to the API over HTTP only. Edge-case IDs refer to edge-case.md §8.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from recommender.config import get_settings
from ui.api_client import ApiClient, ApiError
from ui.view import (
    build_request,
    card_subtitle,
    cost_text,
    empty_tips,
    fallback_note,
    md_escape,
    rating_text,
    source_label,
)

SLOW_AFTER_S = 10  # UI-02: say "taking longer than usual" after this

settings = get_settings()
st.set_page_config(page_title="Bangalore Restaurant Finder", page_icon="🍽️", layout="wide")


def client() -> ApiClient:
    return ApiClient(settings.api_url, settings.ui_timeout_s)


@st.cache_data(ttl=600, show_spinner="Loading neighborhoods and cuisines…")
def load_meta(api_url: str) -> dict:
    # Errors aren't cached, so "Retry" really retries
    return ApiClient(api_url, 15).get_meta()


def on_submit() -> None:
    if st.session_state.location:
        st.session_state.form_error = None
        st.session_state.pending = True
    else:
        st.session_state.form_error = "Choose a neighborhood first."


def run_search(body: dict) -> None:
    """Call the API in a worker thread so the page can update while it waits."""
    status = st.empty()
    status.info("Finding restaurants and asking the AI to rank them…", icon="⏳")
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(client().recommend, body)
        slow_shown = False
        while not future.done():
            time.sleep(0.2)
            if not slow_shown and time.monotonic() - started > SLOW_AFTER_S:
                status.info(
                    "Taking longer than usual… the AI can take up to a minute or so.", icon="⏳"
                )
                slow_shown = True
    status.empty()
    try:
        st.session_state.result = {"body": body, "response": future.result(), "error": None}
    except ApiError as exc:
        st.session_state.result = {"body": body, "response": None, "error": exc}


# --- Page --------------------------------------------------------------------------------

st.session_state.setdefault("pending", False)
st.session_state.setdefault("result", None)
st.session_state.setdefault("form_error", None)

st.title("🍽️ Bangalore Restaurant Finder")
st.caption(
    "Tell us what you're in the mood for. We filter the Zomato Bangalore listings, then an "
    "AI ranks the best matches and explains each pick."
)

try:
    meta = load_meta(settings.api_url)
except ApiError as exc:  # UI-01: no empty form when the API is down
    st.error(f"{exc} Start it with `make api` (or `uvicorn api.main:app`), then retry.")
    if st.button("Retry"):
        load_meta.clear()
        st.rerun()
    st.stop()

budgets = {b["value"]: b["label"] for b in meta["budgets"]}
busy = st.session_state.pending

with st.sidebar:
    st.header("Your preferences")
    with st.form("preferences", border=False):
        st.selectbox(
            "Neighborhood",
            meta["locations"],
            index=None,
            placeholder="Type to search, e.g. Indiranagar",
            key="location",
            help="Bangalore neighborhoods only; the dataset covers Bangalore.",
        )
        st.radio(
            "Budget for two",
            [None, *budgets],
            format_func=lambda v: "Any budget" if v is None else budgets[v].capitalize(),
            key="budget",
        )
        st.multiselect(
            "Cuisines",
            meta["cuisines"],
            max_selections=meta["max_cuisines"],
            placeholder="Any cuisine",
            key="cuisines",
        )
        st.slider("Minimum rating", 0.0, 5.0, 3.5, step=0.5, key="min_rating",
                  help="0 includes new restaurants that aren't rated yet.")  # fmt: skip
        st.text_area(
            "Anything else?",
            placeholder="e.g. family-friendly, quiet, good for groups, rooftop",
            max_chars=meta["max_additional_preferences_chars"],
            key="additional_preferences",
        )
        st.checkbox("Must offer online ordering", key="online_order")
        st.checkbox("Must take table bookings", key="book_table")
        st.slider("Number of results", 1, meta["max_top_k"], 5, key="top_k")
        # UI-03: disabled while a search runs. UI-04: only this button starts a search.
        st.form_submit_button(
            "Searching…" if busy else "Find restaurants",
            type="primary",
            disabled=busy,
            on_click=on_submit,
            width="stretch",
        )
    if st.session_state.form_error:
        st.error(st.session_state.form_error)

if busy:
    st.session_state.pending = False
    run_search(
        build_request(
            location=st.session_state.location,
            budget=st.session_state.budget,
            cuisines=st.session_state.cuisines,
            min_rating=st.session_state.min_rating,
            additional_preferences=st.session_state.additional_preferences,
            online_order=st.session_state.online_order,
            book_table=st.session_state.book_table,
            top_k=st.session_state.top_k,
        )
    )
    st.rerun()  # re-enable the button and show the results


# --- Results -----------------------------------------------------------------------------


def show_error(error: ApiError) -> None:
    if error.kind == "invalid":  # UI-05
        where = f" ({error.field_name})" if error.field_name else ""
        text = md_escape(error.message) + where
        if error.suggestions:
            text += "  \nDid you mean: " + ", ".join(md_escape(s) for s in error.suggestions)
        st.error(text)
    elif error.kind == "server":  # UI-06
        ref = f" Reference: `{error.request_id}`." if error.request_id else ""
        st.error(f"Something went wrong on our side. Please try again.{ref}")
    else:
        st.error(md_escape(error.message))


def show_card(rec: dict) -> None:
    with st.container(border=True):
        head, label = st.columns([5, 1.4], vertical_alignment="center")
        head.markdown(f"#### {rec['rank']}. {md_escape(rec['name'])}")  # UI-19, UI-30
        if rec["ai_generated"]:
            label.badge(source_label(True), icon="✨", color="violet")
        else:
            label.badge(source_label(False), icon="📊", color="gray")
        subtitle = card_subtitle(rec)
        if subtitle:
            st.caption(md_escape(subtitle))
        if rec["cuisines"]:  # UI-15
            st.markdown(" ".join(f":blue-badge[{md_escape(c)}]" for c in rec["cuisines"]))
        rating = rating_text(rec["rating"], rec["votes"], rec["is_new"])
        rating_col, cost_col = st.columns(2)
        rating_col.markdown(f"**{md_escape(rating)}**")
        cost_col.markdown(f"**{md_escape(cost_text(rec['cost_for_two']))}**")
        st.markdown(md_escape(rec["explanation"]))
        if rec.get("url"):  # UI-16, UI-31 (the API only sends https Zomato links)
            st.link_button("View on Zomato", rec["url"])


def show_results(result: dict) -> None:
    if result["error"] is not None:
        show_error(result["error"])
        return
    data, body = result["response"], result["body"]
    recs = data["recommendations"]

    if data["relaxations"]:  # UI-12
        st.warning(
            "**We loosened some filters to find enough matches:**\n"
            + "\n".join(f"- {md_escape(r)}" for r in data["relaxations"])
        )
    if not recs:  # UI-10
        # The API's message has generic tips; these follow the filters actually chosen
        st.info(
            "**No restaurants match these preferences, even after widening the search.**"
            "\n\nIdeas:\n" + "\n".join(f"- {md_escape(t)}" for t in empty_tips(body))
        )
        return

    st.subheader(f"Top {len(recs)} for {body['location']}")
    if data.get("message"):  # UI-11: "Only N restaurants match…"
        st.info(md_escape(data["message"]))
    note = fallback_note(data.get("fallback_reason"))
    if note:
        st.info(note, icon="ℹ️")
    if data.get("summary"):  # UI-20
        with st.container(border=True):
            st.markdown("**✨ AI summary**")
            st.markdown(md_escape(data["summary"]))
    for rec in recs:
        show_card(rec)
    details = [f"{data['candidate_count']} candidates considered"]
    if data.get("model"):
        details.append(f"ranked by {data['model']}")
    if data.get("cached"):
        details.append("served from cache")
    st.caption(" · ".join(details))


if st.session_state.result is None:
    st.info("Choose a neighborhood and your preferences in the sidebar, then press "
            "**Find restaurants**.", icon="👈")  # fmt: skip
else:
    show_results(st.session_state.result)

st.divider()
st.caption(
    md_escape(meta.get("snapshot_note") or "Zomato Bangalore dataset snapshot.")
    + " Ratings, prices and availability may have changed since. Covers Bangalore only."
)
