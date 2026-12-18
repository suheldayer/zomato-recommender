"""Deterministic candidate retrieval: filter, score, relax (architecture.md §4.3–4.4).

Edge-case IDs refer to edge-case.md.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from recommender.config import Settings, get_settings
from recommender.data.repository import RestaurantRepository
from recommender.formatting import budget_range_label
from recommender.models import UserPreferences

RATING_RELAX_STEP = 0.5

# Which budget bands to add when relaxing, per chosen band (RET-21)
BUDGET_NEIGHBOURS: dict[str, list[str]] = {
    "low": ["medium"],
    "medium": ["low", "high"],
    "high": ["medium"],
}

SCORE_WEIGHTS = {"rating": 0.6, "votes": 0.3, "cuisine": 0.1}


# --- Keyword map for free-text preferences (architecture.md §4.3) ------------------------

# Phrase pattern -> structured filter. Only positive phrases; see _NEGATION.
_KEYWORDS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(online order(ing)?|order(ing)? online)\b"), "online_order", "true"),
    (re.compile(r"\b(table booking|book(ing)? a table|table reservation|reserve a table)\b"),
     "book_table", "true"),
    (re.compile(r"\b(caf[eé]s?|coffee shops?)\b"), "rest_type", "Cafe"),
    (re.compile(r"\bquick bites?\b"), "rest_type", "Quick Bites"),
    (re.compile(r"\bfine dining\b"), "rest_type", "Fine Dining"),
    (re.compile(r"\bcasual dining\b"), "rest_type", "Casual Dining"),
    (re.compile(r"\b(pubs?)\b"), "rest_type", "Pub"),
    (re.compile(r"\b(bars?)\b"), "rest_type", "Bar"),
    (re.compile(r"\b(micro ?brewer(y|ies)|brewer(y|ies))\b"), "rest_type", "Microbrewery"),
    (re.compile(r"\blounges?\b"), "rest_type", "Lounge"),
    (re.compile(r"\bbaker(y|ies)\b"), "rest_type", "Bakery"),
    (re.compile(r"\bdessert (parlou?rs?|places?|shops?)\b"), "rest_type", "Dessert Parlor"),
    (re.compile(r"\bfood courts?\b"), "rest_type", "Food Court"),
    (re.compile(r"\bbuffets?\b"), "listing_type", "Buffet"),
]  # fmt: skip

# A clause containing any of these is left to the LLM (IN-52)
_NEGATION = re.compile(r"\b(no|not|non|don'?t|do not|without|avoid|except|never|nothing)\b|n't\b")
_CLAUSE_SPLIT = re.compile(r"[,;.!?\n]|\band\b|\bbut\b|\bor\b")


@dataclass(frozen=True)
class KeywordFilters:
    online_order: bool | None = None
    book_table: bool | None = None
    rest_types: frozenset[str] = frozenset()
    listing_types: frozenset[str] = frozenset()
    matched_phrases: tuple[str, ...] = ()


def parse_keywords(text: str) -> KeywordFilters:
    """Turn positive phrases like 'cafe' or 'table booking' into filters (IN-52)."""
    online_order = book_table = None
    rest_types: set[str] = set()
    listing_types: set[str] = set()
    matched: list[str] = []
    for clause in _CLAUSE_SPLIT.split(text.casefold()):
        if not clause.strip() or _NEGATION.search(clause):
            continue
        for pattern, kind, value in _KEYWORDS:
            found = pattern.search(clause)
            if not found:
                continue
            matched.append(found.group(0))
            if kind == "online_order":
                online_order = True
            elif kind == "book_table":
                book_table = True
            elif kind == "rest_type":
                rest_types.add(value)
            elif kind == "listing_type":
                listing_types.add(value)
    return KeywordFilters(
        online_order=online_order,
        book_table=book_table,
        rest_types=frozenset(rest_types),
        listing_types=frozenset(listing_types),
        matched_phrases=tuple(matched),
    )


# --- Filters -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Filters:
    """The filters actually applied (after any relaxation)."""

    locations: frozenset[str]  # the chosen neighborhood, plus nearby ones if relaxed
    budgets: frozenset[str] | None  # None = any budget
    cuisines: tuple[str, ...]  # empty = any cuisine
    min_rating: float
    online_order: bool | None
    book_table: bool | None
    rest_types: frozenset[str]  # empty = any; otherwise any-of
    listing_types: frozenset[str]  # empty = any; otherwise any-of

    def mask(self, df: pd.DataFrame) -> pd.Series:
        m = df["location"].isin(self.locations)
        if self.budgets is not None:
            m &= df["budget_band"].isin(self.budgets)  # missing cost never matches (RET-06)
        if self.cuisines:
            wanted = frozenset(c.casefold() for c in self.cuisines)
            m &= df["_cuisine_keys"].map(lambda keys: not keys.isdisjoint(wanted))  # RET-04/05
        if self.min_rating > 0:
            m &= df["rating"].notna() & (df["rating"] >= self.min_rating)  # IN-32, RET-07
        if self.online_order is not None:
            m &= df["online_order"].fillna(False) == self.online_order
        if self.book_table is not None:
            m &= df["book_table"].fillna(False) == self.book_table
        if self.rest_types:
            wanted = frozenset(t.casefold() for t in self.rest_types)
            m &= df["_rest_type_keys"].map(lambda keys: not keys.isdisjoint(wanted))  # RET-09
        if self.listing_types:
            wanted = frozenset(t.casefold() for t in self.listing_types)
            m &= df["_listing_keys"].map(lambda keys: not keys.isdisjoint(wanted))
        return m.fillna(False).astype(bool)


@dataclass
class RetrievalResult:
    candidates: pd.DataFrame  # ordered best first; has `score` and `matched_exactly`
    relaxations: list[str]  # plain-English description of each loosening step taken
    filters: Filters  # final filters, after relaxation
    exact_filters: Filters  # filters exactly as the user asked
    keyword_filters: KeywordFilters
    total_matches: int  # matches before the MAX_CANDIDATES cut
    message: str | None = None  # shown to the user when results are empty or few
    notes: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.candidates.empty

    def __iter__(self):  # allows: candidates, relaxations = retriever.find(prefs)
        return iter((self.candidates, self.relaxations))


# --- Retriever ---------------------------------------------------------------------------


class CandidateRetriever:
    def __init__(
        self,
        repository: RestaurantRepository,
        settings: Settings | None = None,
        adjacency: dict[str, list[str]] | None = None,
    ):
        self._repo = repository
        self._settings = settings or get_settings()
        self._adjacency = adjacency or {}  # optional nearby-neighborhood map (RET-27)

    def find(self, prefs: UserPreferences) -> RetrievalResult:
        """Filter, relax if needed, score and cut to MAX_CANDIDATES.

        Raises InvalidPreferenceError for an unknown location or cuisine.
        """
        df = self._repo.dataframe()
        location = self._repo.resolve_location(prefs.location)
        cuisines = tuple(self._repo.resolve_cuisines(prefs.cuisines))
        keywords = parse_keywords(prefs.additional_preferences)

        exact = Filters(
            locations=frozenset({location}),
            budgets=frozenset({prefs.budget.value}) if prefs.budget else None,
            cuisines=cuisines,
            min_rating=prefs.min_rating,
            # Toggles the user set win over keywords in free text (IN-53)
            online_order=prefs.online_order if prefs.online_order is not None
            else keywords.online_order,
            book_table=prefs.book_table if prefs.book_table is not None
            else keywords.book_table,
            rest_types=keywords.rest_types,
            listing_types=keywords.listing_types,
        )  # fmt: skip

        exact_mask = exact.mask(df)
        filters, mask, relaxations = exact, exact_mask, []
        for step in (self._relax_budget, self._relax_rating, self._relax_location):
            if int(mask.sum()) >= prefs.top_k:
                break
            relaxed = step(filters, prefs, int(mask.sum()))
            if relaxed is None:  # step doesn't apply (RET-24, RET-26, RET-27)
                continue
            filters, message = relaxed
            mask = filters.mask(df)
            relaxations.append(message)

        matches = df[mask].copy()
        matches["matched_exactly"] = exact_mask[mask]
        matches["score"] = self._score(matches, cuisines)
        matches = matches.sort_values(
            ["matched_exactly", "score", "votes", "name", "restaurant_id"],
            ascending=[False, False, False, True, True],
            kind="stable",
        )  # exact matches first (RET-29); repeatable tie-break (RET-13)
        candidates = matches.head(self._settings.max_candidates).reset_index(drop=True)

        message = None
        if candidates.empty:  # RET-23
            message = (
                "No restaurants match these preferences, even after widening the search. "
                "Try another neighborhood, a lower minimum rating, or a different budget."
            )
        elif len(matches) < prefs.top_k:  # RET-22
            noun = "restaurant matches" if len(matches) == 1 else "restaurants match"
            message = f"Only {len(matches)} {noun} these preferences."

        return RetrievalResult(
            candidates=candidates,
            relaxations=relaxations,
            filters=filters,
            exact_filters=exact,
            keyword_filters=keywords,
            total_matches=len(matches),
            message=message,
        )

    # --- Relaxation steps (RET-20): each returns (new filters, message) or None ---------

    def _relax_budget(self, f: Filters, prefs: UserPreferences, found: int):
        if prefs.budget is None:  # RET-26
            return None
        chosen = prefs.budget.value
        added = [b for b in BUDGET_NEIGHBOURS[chosen] if b not in (f.budgets or set())]
        if not added:
            return None
        low, medium = self._settings.budget_low_max, self._settings.budget_medium_max
        new = Filters(**{**f.__dict__, "budgets": frozenset({*(f.budgets or ()), *added})})
        added_labels = " and ".join(budget_range_label(b, low, medium) for b in added)
        return new, (
            f"Only {found} {_plural(found)} matched your "
            f"{budget_range_label(chosen, low, medium)} budget, so {added_labels} "
            "options are included too."
        )

    def _relax_rating(self, f: Filters, prefs: UserPreferences, found: int):
        if f.min_rating <= 0:  # RET-24
            return None
        new_rating = max(0.0, round(f.min_rating - RATING_RELAX_STEP, 1))  # RET-25
        new = Filters(**{**f.__dict__, "min_rating": new_rating})
        message = (
            f"Only {found} {_plural(found)} rated {f.min_rating:.1f}+ matched, so the "
            f"minimum rating was lowered to {new_rating:.1f}."
        )
        if new_rating == 0:  # RET-30
            message += " Restaurants without a rating yet are included."
        return new, message

    def _relax_location(self, f: Filters, prefs: UserPreferences, found: int):
        home = self._repo.resolve_location(prefs.location)
        known = set(self._repo.get_locations())
        nearby = [loc for loc in self._adjacency.get(home, []) if loc in known]
        nearby = [loc for loc in nearby if loc not in f.locations]
        if not nearby:  # RET-27
            return None
        new = Filters(**{**f.__dict__, "locations": f.locations | set(nearby)})
        return new, (
            f"Only {found} {_plural(found)} matched in {home}, so nearby "
            f"{', '.join(nearby)} {'is' if len(nearby) == 1 else 'are'} included too."
        )

    # --- Scoring (architecture.md §4.4) --------------------------------------------------

    @staticmethod
    def _score(df: pd.DataFrame, cuisines: tuple[str, ...]) -> pd.Series:
        if df.empty:
            return pd.Series(dtype="float64")
        rating = _min_max(df["rating"].astype("float64").fillna(np.nan))  # RET-10, RET-11
        votes = _min_max(np.log1p(df["votes"].clip(lower=0).astype("float64")))  # RET-14
        if cuisines:
            wanted = frozenset(c.casefold() for c in cuisines)
            cuisine = df["_cuisine_keys"].map(lambda keys: len(keys & wanted) / len(wanted))
        else:
            cuisine = pd.Series(0.0, index=df.index)
        return (
            SCORE_WEIGHTS["rating"] * rating
            + SCORE_WEIGHTS["votes"] * votes
            + SCORE_WEIGHTS["cuisine"] * cuisine.astype("float64")
        )


def _min_max(values: pd.Series) -> pd.Series:
    """Scale to 0–1. Missing values -> 0. All-equal values -> 0 (no NaN, RET-10, RET-12)."""
    lo, hi = values.min(skipna=True), values.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or math.isclose(lo, hi):
        return pd.Series(0.0, index=values.index)
    return ((values - lo) / (hi - lo)).fillna(0.0)


def _plural(n: int) -> str:
    return "restaurant" if n == 1 else "restaurants"


__all__ = [
    "CandidateRetriever",
    "Filters",
    "KeywordFilters",
    "RetrievalResult",
    "parse_keywords",
]
