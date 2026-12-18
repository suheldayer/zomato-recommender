"""Display helpers for the Streamlit UI. Pure functions, so they can be unit-tested.

Edge-case IDs refer to edge-case.md §8.
"""

from __future__ import annotations

import re
from typing import Any

from recommender.formatting import format_inr

# Characters with a meaning in Streamlit markdown: CommonMark punctuation, `$` (LaTeX),
# and `:` (Streamlit's :color[...] and emoji shortcodes).
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")


def md_escape(text: Any) -> str:
    """Make LLM or dataset text show literally in st.markdown (UI-30, SEC-03).

    Never combine this with `unsafe_allow_html=True`.
    """
    text = " ".join(str(text or "").split())
    return _MD_SPECIAL.sub(r"\\\1", text)


def votes_text(votes: int) -> str:
    """'1,520 votes', '1 vote' (UI-18)."""
    return f"{votes:,} {'vote' if votes == 1 else 'votes'}"


def rating_text(rating: float | None, votes: int, is_new: bool) -> str:
    """'★ 4.3 · 1,520 votes', or a plain note when there's no rating (UI-13)."""
    if rating is None:
        return "New, not yet rated" if is_new else "No rating yet"
    return f"★ {rating:.1f} · {votes_text(votes)}"


def cost_text(cost_for_two: int | None) -> str:
    """'₹1,200 for two' with Indian digit grouping (UI-14, UI-17)."""
    return "Cost not listed" if cost_for_two is None else f"{format_inr(cost_for_two)} for two"


def source_label(ai_generated: bool) -> str:
    """Card label, so mixed AI and fallback cards are told apart (UI-21)."""
    return "AI-generated" if ai_generated else "Ranked by rating"


def card_subtitle(rec: dict) -> str:
    parts = [rec.get("rest_type"), rec.get("location")]
    return " · ".join(p for p in parts if p)


FALLBACK_NOTES = {
    "no_credentials": "AI explanations are switched off (no API credentials are set up).",
    "auth": "AI explanations are switched off (the API key was rejected).",
    "timeout": "The AI took too long to answer.",
    "rate_limited": "The AI service is busy right now.",
    "call_limit": "The AI usage limit for now has been reached.",
}


def fallback_note(reason: str | None) -> str | None:
    """Why there are no AI explanations, in plain words."""
    if not reason:
        return None
    why = FALLBACK_NOTES.get(reason, "The AI couldn't answer this time.")
    return f"{why} Results are ranked by rating and votes instead."


def empty_tips(prefs: dict) -> list[str]:
    """Ideas to get results when nothing matches (UI-10)."""
    tips = ["Try a nearby or larger neighborhood."]
    if prefs.get("min_rating", 0) > 0:
        tips.append("Lower the minimum rating.")
    if prefs.get("budget"):
        tips.append("Choose 'Any budget' or a wider band.")
    if prefs.get("cuisines"):
        tips.append("Remove a cuisine, or pick a more common one.")
    if prefs.get("online_order") or prefs.get("book_table"):
        tips.append("Turn off the online-order or table-booking requirement.")
    if prefs.get("additional_preferences"):
        tips.append("Remove words like 'cafe' or 'buffet' from the extra preferences.")
    return tips


def build_request(
    *,
    location: str,
    budget: str | None,
    cuisines: list[str],
    min_rating: float,
    additional_preferences: str,
    online_order: bool,
    book_table: bool,
    top_k: int,
) -> dict:
    """The POST /recommendations body. Unticked toggles mean 'don't care', not 'no'."""
    return {
        "location": location,
        "budget": budget,
        "cuisines": cuisines,
        "min_rating": min_rating,
        "additional_preferences": additional_preferences.strip(),
        "online_order": True if online_order else None,
        "book_table": True if book_table else None,
        "top_k": top_k,
    }
