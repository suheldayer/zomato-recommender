"""Tests for models, repository and candidate retrieval. IDs refer to edge-case.md."""

import json

import pandas as pd
import pytest
from pydantic import ValidationError

from recommender.config import Settings
from recommender.data.ingest import write_outputs
from recommender.data.repository import (
    DataNotFoundError,
    InvalidPreferenceError,
    RestaurantRepository,
)
from recommender.formatting import budget_range_label, format_inr
from recommender.models import UserPreferences
from recommender.retrieval import CandidateRetriever, parse_keywords


def ids(result):
    return list(result.candidates["restaurant_id"])


@pytest.fixture
def retriever(repo, settings):
    return CandidateRetriever(repo, settings)


# --- UserPreferences ---------------------------------------------------------------------


def test_prefs_defaults_and_cleaning():
    p = UserPreferences(location="  Indiranagar ", cuisines=[" Italian", "italian", " "])
    assert p.location == "Indiranagar"
    assert p.cuisines == ["Italian"]  # IN-11, IN-13
    assert p.top_k == 5 and p.min_rating == 0 and p.budget is None


@pytest.mark.parametrize(
    "bad",
    [
        {"location": ""},  # IN-01
        {"location": "   "},
        {"location": "X", "budget": "cheap"},  # IN-21
        {"location": "X", "min_rating": -0.1},  # IN-30
        {"location": "X", "min_rating": 5.1},
        {"location": "X", "top_k": 0},  # IN-40
        {"location": "X", "top_k": 11},
        {"location": "X", "cuisines": [f"c{i}" for i in range(11)]},  # IN-15
        {"location": "X", "additional_preferences": "x" * 301},  # IN-51
    ],
)
def test_prefs_rejects_bad_values(bad):
    with pytest.raises(ValidationError):
        UserPreferences(**bad)


def test_prefs_punctuation_only_extras_is_empty():  # IN-56
    assert (
        UserPreferences(location="X", additional_preferences=" ?!, ").additional_preferences == ""
    )


# --- Formatting --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "amount,text",
    [(0, "₹0"), (500, "₹500"), (1200, "₹1,200"), (12000, "₹12,000"), (120000, "₹1,20,000"),
     (12345678, "₹1,23,45,678")],
)  # fmt: skip
def test_format_inr(amount, text):  # UI-17
    assert format_inr(amount) == text


def test_budget_range_label():
    assert budget_range_label("medium", 500, 1500) == "medium (₹501–₹1,500)"


# --- Repository ----------------------------------------------------------------------------


def test_repository_vocabularies(repo):
    assert "Indiranagar" in repo.get_locations()
    assert "Italian" in repo.get_cuisines()
    assert {"Cafe", "Pub", "Bar", "Fine Dining"} <= set(repo.get_rest_types())


def test_budget_band_computed_at_load(restaurants_df):  # CFG-04, DATA-14
    s = Settings(_env_file=None, budget_low_max=500, budget_medium_max=1500)
    df = RestaurantRepository(restaurants_df, {}, s).dataframe().set_index("restaurant_id")
    assert df.loc["r_it05", "budget_band"] == "low"  # 500
    assert df.loc["r_it03", "budget_band"] == "medium"  # 501
    assert df.loc["r_it01", "budget_band"] == "medium"  # 1500
    assert df.loc["r_it06", "budget_band"] == "high"  # 1501
    assert pd.isna(df.loc["r_it08", "budget_band"])  # missing cost
    # New thresholds apply without re-ingesting
    s2 = Settings(_env_file=None, budget_low_max=600, budget_medium_max=2000)
    df2 = RestaurantRepository(restaurants_df, {}, s2).dataframe().set_index("restaurant_id")
    assert df2.loc["r_it06", "budget_band"] == "medium"


def test_get_by_ids_keeps_order_and_skips_unknown(repo):
    rows = repo.get_by_ids(["r_it03", "r_nope", "r_it01"])
    assert list(rows["restaurant_id"]) == ["r_it03", "r_it01"]


@pytest.mark.parametrize("typed", ["Indiranagar", "indiranagar", " INDIRANAGAR ", "Indiranagar."])
def test_resolve_location_normalizes(repo, typed):  # IN-02
    assert repo.resolve_location(typed) == "Indiranagar"


def test_resolve_location_unknown_suggests(repo):  # IN-03
    with pytest.raises(InvalidPreferenceError) as exc:
        repo.resolve_location("Indranagar")
    assert exc.value.field == "location"
    assert "Indiranagar" in exc.value.suggestions


@pytest.mark.parametrize("city", ["Bangalore", "bengaluru", "Delhi"])
def test_resolve_location_city_names(repo, city):  # IN-04
    with pytest.raises(InvalidPreferenceError, match="city"):
        repo.resolve_location(city)


def test_resolve_location_real_area_named_after_city(repo):
    assert repo.resolve_location("west bangalore") == "West Bangalore"


def test_resolve_cuisines(repo):  # IN-11, IN-12, IN-13
    assert repo.resolve_cuisines(["italian", "Italian", "PIZZA"]) == ["Italian", "Pizza"]
    with pytest.raises(InvalidPreferenceError) as exc:
        repo.resolve_cuisines(["Italien"])
    assert "Italian" in exc.value.suggestions


def test_load_missing_files(tmp_path, settings):  # API-04
    with pytest.raises(DataNotFoundError, match="ingest"):
        RestaurantRepository.load(tmp_path, settings)


def test_load_round_trip_and_version_check(tmp_path, restaurants_df, settings):  # DATA-55
    write_outputs(restaurants_df, {"raw_rows": len(restaurants_df)}, tmp_path)
    repo = RestaurantRepository.load(tmp_path, settings)
    assert len(repo.dataframe()) == len(restaurants_df)
    assert repo.dataframe().loc[0, "cuisines"] == ["Italian"]  # plain list, not numpy

    meta_path = tmp_path / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["dataset_version"] = "stale"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(DataNotFoundError, match="doesn't match"):
        RestaurantRepository.load(tmp_path, settings)


# --- Keyword map -----------------------------------------------------------------------------


def test_keywords_positive_phrases():
    k = parse_keywords("A cafe with online ordering and table booking")
    assert k.rest_types == {"Cafe"}
    assert k.online_order is True and k.book_table is True


def test_keywords_any_of_types_and_buffet():
    k = parse_keywords("pub or bar, maybe a buffet")
    assert k.rest_types == {"Pub", "Bar"}
    assert k.listing_types == {"Buffet"}


@pytest.mark.parametrize(
    "text",
    ["no cafes please", "not a pub", "don't need table booking", "without online order",
     "avoid quick bites", "I don't want a bar"],
)  # fmt: skip
def test_keywords_negation_ignored(text):  # IN-52
    k = parse_keywords(text)
    assert not k.rest_types and k.online_order is None and k.book_table is None


def test_keywords_negation_only_affects_its_clause():
    k = parse_keywords("no pubs, but a cafe is fine")
    assert k.rest_types == {"Cafe"}


@pytest.mark.parametrize("text", ["family-friendly, quick service", "romantic", "barbecue", ""])
def test_keywords_subjective_text_not_mapped(text):
    k = parse_keywords(text)
    assert not k.rest_types and not k.listing_types and k.online_order is None


# --- Filtering ----------------------------------------------------------------------------------


def test_basic_filters(retriever):  # RET-01
    r = retriever.find(UserPreferences(location="Indiranagar", budget="medium",
                                       cuisines=["Italian"], min_rating=4.0, top_k=3))  # fmt: skip
    # Medium, Italian, >=4.0: Alpha, Beta, Gamma, Lambda Cafe (Cafe+Italian). Not: Delta (3.6),
    # Epsilon (low), Zeta (high), Eta (unrated), Theta (no cost).
    assert set(ids(r)) == {"r_it01", "r_it02", "r_it03", "r_cf01"}
    assert r.relaxations == [] and r.message is None
    assert r.candidates["matched_exactly"].all()


def test_location_only(retriever):
    r = retriever.find(UserPreferences(location="koramangala 5th block"))
    assert set(ids(r)) == {"r_ko01", "r_ko02"}


def test_cuisine_exact_match_not_substring(retriever):  # RET-05
    r = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Chinese"], top_k=1))
    assert ids(r) == ["r_ch01"]  # not "Indo-Chinese"


def test_multiple_cuisines_any_of(retriever):  # RET-04
    r = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Chinese", "Thai"],
                                       top_k=3))  # fmt: skip
    assert set(ids(r)) == {"r_ch01", "r_eq01", "r_eq02"}


def test_min_rating_zero_includes_unrated(retriever):  # IN-31
    r = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Italian"], top_k=1))
    assert "r_it07" in ids(r)


def test_min_rating_excludes_unrated(retriever):  # IN-32, RET-07
    r = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Italian"],
                                       min_rating=0.1, top_k=1))  # fmt: skip
    assert "r_it07" not in ids(r)


def test_missing_cost_excluded_only_when_budget_chosen(retriever):  # RET-06
    with_budget = retriever.find(UserPreferences(location="Indiranagar", budget="medium",
                                                 cuisines=["Italian"], top_k=1))  # fmt: skip
    without = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Italian"],
                                             top_k=1))  # fmt: skip
    assert "r_it08" not in ids(with_budget)
    assert "r_it08" in ids(without)


def test_toggles(retriever):
    r = retriever.find(UserPreferences(location="Indiranagar", book_table=True, top_k=1))
    assert set(ids(r)) == {"r_it06", "r_pb01"}


def test_keyword_filters_applied(retriever):  # RET-08, RET-09
    cafe = retriever.find(UserPreferences(location="Indiranagar", additional_preferences="cafe",
                                          top_k=1))  # fmt: skip
    assert ids(cafe) == ["r_cf01"]
    bar = retriever.find(UserPreferences(location="Indiranagar", additional_preferences="a bar",
                                         top_k=1))  # fmt: skip
    assert ids(bar) == ["r_pb01"]  # rest_type "Pub, Bar" matches "Bar"
    buffet = retriever.find(UserPreferences(location="Indiranagar", additional_preferences="buffet",
                                            top_k=1))  # fmt: skip
    assert ids(buffet) == ["r_bf01"]


def test_toggle_overrides_keyword(retriever):  # IN-53
    r = retriever.find(UserPreferences(location="Indiranagar", additional_preferences="cafe",
                                       online_order=True, top_k=1))  # fmt: skip
    # Lambda Cafe has online_order=False: the explicit toggle wins over nothing, keyword adds Cafe
    assert r.empty
    r2 = retriever.find(UserPreferences(location="Indiranagar",
                                        additional_preferences="online order", online_order=False,
                                        top_k=1))  # fmt: skip
    assert r2.filters.online_order is False


def test_unknown_location_raises(retriever):
    with pytest.raises(InvalidPreferenceError):
        retriever.find(UserPreferences(location="Atlantis"))


def test_unknown_cuisine_raises(retriever):  # IN-12
    with pytest.raises(InvalidPreferenceError):
        retriever.find(UserPreferences(location="Indiranagar", cuisines=["Klingon"]))


# --- Scoring -----------------------------------------------------------------------------------


def test_score_ordering(retriever):
    r = retriever.find(UserPreferences(location="Indiranagar", budget="medium",
                                       cuisines=["Italian"], min_rating=4.0, top_k=4))  # fmt: skip
    scores = list(r.candidates["score"])
    assert scores == sorted(scores, reverse=True)
    assert ids(r)[0] == "r_it01"  # highest rating and most votes


def test_score_equal_values_no_nan_and_stable_ties(retriever):  # RET-10, RET-13
    r = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Thai"], top_k=2))
    assert not r.candidates["score"].isna().any()
    assert ids(r) == ["r_eq02", "r_eq01"]  # same score and votes: name order (Omicron < Xi)


def test_single_candidate_score(retriever):  # RET-12
    r = retriever.find(UserPreferences(location="Ulsoor", top_k=1))
    assert ids(r) == ["r_ul01"] and r.candidates["score"].notna().all()


def test_unrated_scores_below_rated(retriever):  # RET-11
    r = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Italian"]))
    assert ids(r)[-1] == "r_it07"


def test_cut_to_max_candidates(repo):  # RET-01
    s = Settings(_env_file=None, max_candidates=10)
    many = UserPreferences(location="Indiranagar", top_k=5)
    r = CandidateRetriever(repo, s).find(many)
    assert len(r.candidates) == 10
    assert r.total_matches == 15


# --- Relaxation ----------------------------------------------------------------------------------


def test_exactly_top_k_no_relaxation(retriever):  # RET-02
    r = retriever.find(UserPreferences(location="Indiranagar", budget="medium",
                                       cuisines=["Italian"], min_rating=4.0, top_k=4))  # fmt: skip
    assert r.relaxations == []


def test_budget_relaxed_first_and_exact_matches_ranked_first(retriever):  # RET-20, RET-29
    r = retriever.find(UserPreferences(location="Indiranagar", budget="low",
                                       cuisines=["Italian"], min_rating=4.0, top_k=3))  # fmt: skip
    assert len(r.relaxations) == 1
    assert "low (up to ₹500)" in r.relaxations[0] and "medium" in r.relaxations[0]
    assert r.filters.budgets == {"low", "medium"}  # RET-21: low -> + medium
    assert ids(r)[0] == "r_it05"  # the only exact (low) match comes first
    assert r.candidates["matched_exactly"].tolist()[0] is True
    assert not r.candidates["matched_exactly"].iloc[1:].any()


def test_medium_budget_relaxes_both_ways(retriever):  # RET-21
    r = retriever.find(UserPreferences(location="Indiranagar", budget="medium",
                                       cuisines=["Italian"], min_rating=4.6, top_k=2))  # fmt: skip
    assert r.filters.budgets == {"low", "medium", "high"}


def test_rating_relaxed_after_budget(retriever):  # RET-20
    r = retriever.find(UserPreferences(location="Indiranagar", budget="high",
                                       cuisines=["Italian"], min_rating=4.9, top_k=2))  # fmt: skip
    assert len(r.relaxations) == 2
    assert "budget" in r.relaxations[0]
    assert "4.9+" in r.relaxations[1] and "4.4" in r.relaxations[1]
    assert r.filters.min_rating == 4.4


def test_no_budget_skips_budget_step(retriever):  # RET-26
    r = retriever.find(UserPreferences(location="Indiranagar", cuisines=["Italian"],
                                       min_rating=4.7, top_k=3))  # fmt: skip
    assert len(r.relaxations) == 1 and "rating" in r.relaxations[0]


def test_rating_zero_skips_rating_step(retriever):  # RET-24
    r = retriever.find(UserPreferences(location="Ulsoor", top_k=5))
    assert r.relaxations == []
    assert r.message == "Only 1 restaurant matches these preferences."  # RET-22


def test_rating_relax_clamps_and_mentions_unrated(retriever):  # RET-25, RET-30
    r = retriever.find(UserPreferences(location="BTM", cuisines=["Biryani"], min_rating=0.3,
                                       top_k=2))  # fmt: skip
    assert r.filters.min_rating == 0.0
    assert "without a rating" in r.relaxations[-1]


def test_empty_after_all_relaxations(retriever):  # RET-23
    r = retriever.find(UserPreferences(location="Ulsoor", cuisines=["Sushi"], min_rating=4.5))
    assert r.empty
    assert r.message and "No restaurants match" in r.message


def test_location_relaxation_with_adjacency(repo, settings):  # RET-20 step 3
    nearby = {"Ulsoor": ["Indiranagar", "Not A Real Place"]}
    r = CandidateRetriever(repo, settings, adjacency=nearby).find(
        UserPreferences(location="Ulsoor", cuisines=["Italian"], min_rating=4.5, top_k=3)
    )
    assert r.filters.locations == {"Ulsoor", "Indiranagar"}
    assert "nearby Indiranagar is included" in r.relaxations[-1]
    assert ids(r)[0] == "r_ul01"  # exact match first


def test_location_relaxation_skipped_without_map(retriever):  # RET-27
    r = retriever.find(UserPreferences(location="Ulsoor", cuisines=["Italian"], min_rating=4.5,
                                       top_k=3))  # fmt: skip
    assert r.filters.locations == {"Ulsoor"}
    assert len(r.relaxations) == 1  # rating only


def test_result_unpacks_like_plan(retriever):
    candidates, relaxations = retriever.find(UserPreferences(location="Ulsoor"))
    assert len(candidates) == 1 and relaxations == []
