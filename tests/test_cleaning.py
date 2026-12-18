"""Tests for recommender.data.cleaning and the ingest transform. IDs refer to edge-case.md."""

import math

import pandas as pd
import pytest

from recommender.data import cleaning as c
from recommender.data.ingest import IngestError, transform

# The repeated mis-encoding the real dataset uses for "é"
GARBLED_E = "Ã\x83Â\x83Ã\x82Â\x83Ã\x83Â\x82Ã\x82Â\x83Ã\x83Â\x83Ã\x82Â\x82Ã\x83Â\x82Ã\x82Â©"


# --- parse_rate / is_new_rating ------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("4.1/5", 4.1),  # DATA-01
        ("4.1 /5", 4.1),  # DATA-02
        (" 3.9 / 5 ", 3.9),
        ("5/5", 5.0),
        ("0/5", 0.0),
        ("NEW", None),  # DATA-03
        ("new", None),
        ("-", None),  # DATA-04
        ("", None),
        (None, None),
        (float("nan"), None),
        ("N/A", None),  # DATA-05
        ("4.1/10", None),
        ("6.0/5", None),  # DATA-06
    ],
)
def test_parse_rate(raw, expected):
    assert c.parse_rate(raw) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [("NEW", True), (" new ", True), ("-", False), (None, False), ("4.1/5", False)],
)
def test_is_new_rating(raw, expected):
    assert c.is_new_rating(raw) is expected


# --- parse_cost ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("800", 800),  # DATA-10
        ("1,200", 1200),
        ("12,000", 12000),
        (" 450 ", 450),
        (None, None),  # DATA-11
        (float("nan"), None),
        ("", None),
        ("0", None),  # DATA-12
        ("-100", None),
        ("abc", None),
        ("6000", 6000),  # DATA-13
    ],
)
def test_parse_cost(raw, expected):
    assert c.parse_cost(raw) == expected


# --- parse_bool ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [("Yes", True), ("no", False), (" YES ", True), ("maybe", None), (None, None)],
)
def test_parse_bool(raw, expected):
    assert c.parse_bool(raw) is expected


# --- split_list / casing ---------------------------------------------------------------


def test_split_list_basic():
    assert c.split_list("North Indian, Chinese, Thai") == ["North Indian", "Chinese", "Thai"]


@pytest.mark.parametrize("raw", [None, float("nan"), "", "  ", ",,"])
def test_split_list_empty(raw):  # DATA-20
    assert c.split_list(raw) == []


def test_split_list_stray_commas_and_spaces():  # DATA-21
    assert c.split_list("Chinese, , Thai,") == ["Chinese", "Thai"]
    assert c.split_list("  Fast   Food ,Pizza") == ["Fast Food", "Pizza"]


def test_split_list_keeps_casing_and_dedupes():  # DATA-23
    assert c.split_list("BBQ, Chinese, bbq") == ["BBQ", "Chinese"]


def test_canonical_casing_picks_most_common():  # DATA-22, DATA-24
    casing = c.canonical_casing([["Fast Food"], ["Fast Food"], ["Fast food"], ["BBQ"]])
    assert casing["fast food"] == "Fast Food"
    assert casing["bbq"] == "BBQ"
    assert c.apply_casing(["Fast food", "Fast Food", "Thai"], casing) == ["Fast Food", "Thai"]


def test_canonical_casing_tie_is_stable():
    casing = c.canonical_casing([["Hot dogs"], ["Hot Dogs"]])
    assert casing["hot dogs"] == "Hot Dogs"  # alphabetical tie-break


# --- fix_text --------------------------------------------------------------------------


def test_fix_text_repairs_repeated_encoding():  # DATA-33, DATA-48
    assert c.fix_text(f"Caf{GARBLED_E} Down The Alley") == "Café Down The Alley"


def test_fix_text_keeps_real_accents_and_unescapes_html():
    assert c.fix_text("Piñata &amp; Crème") == "Piñata & Crème"


def test_fix_text_removes_unrepairable_garbage():
    assert c.fix_text("itÃ\u0083\u0083Ã\u0082\u0092s great") == "its great"


def test_fix_text_whitespace_and_missing():
    assert c.fix_text("  a \n\t b  ") == "a b"
    assert c.fix_text(None) is None
    assert c.fix_text("   ") is None


# --- extract_review_snippets -------------------------------------------------------------

REVIEWS = (
    "[('Rated 4.0', 'RATED\\n  A beautiful place to dine in. The interiors are lovely.'), "
    "('Rated 3.0', 'RATED\\n  ok'), "
    "('Rated 5.0', 'RATED\\n  Great place to come with kids, the staff is friendly and quick.'), "
    "('Rated 4.0', 'RATED\\n  A beautiful place to dine in. The interiors are lovely.'), "
    "('Rated 2.0', 'RATED\\n  Service was slow but the food made up for it in the end.')]"
)


def test_review_snippets_parsed_cleaned_and_deduped():
    snippets = c.extract_review_snippets(REVIEWS, n=3)
    assert snippets == [
        "A beautiful place to dine in. The interiors are lovely.",
        "Great place to come with kids, the staff is friendly and quick.",
        "Service was slow but the food made up for it in the end.",
    ]  # "ok" too short (skipped), duplicate removed, "RATED" prefix stripped (DATA-32)


def test_review_snippets_limit():
    assert len(c.extract_review_snippets(REVIEWS, n=1)) == 1


@pytest.mark.parametrize("raw", ["[]", None, "", "[('Rated 4.0', 'unterminated", "not a list"])
def test_review_snippets_bad_input(raw):  # DATA-30, DATA-31
    assert c.extract_review_snippets(raw) == []


def test_review_snippets_truncated_at_word_boundary():  # DATA-34
    long_text = "word " * 100
    (snippet,) = c.extract_review_snippets(f"[('Rated 4.0', 'RATED\\n  {long_text}')]", max_len=50)
    assert len(snippet) <= 50
    assert snippet.endswith("…")
    assert not snippet[:-1].endswith(" ")


# --- budget_band ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "cost,expected",
    [
        (1, "low"),
        (500, "low"),  # DATA-14 edges
        (501, "medium"),
        (1500, "medium"),
        (1501, "high"),
        (6000, "high"),
        (None, None),
        (math.nan, None),
        (0, None),
    ],
)
def test_budget_band(cost, expected):
    assert c.budget_band(cost, 500, 1500) == expected


# --- identity ----------------------------------------------------------------------------


def test_restaurant_id_stable_and_normalized():  # DATA-43
    a = c.make_restaurant_id("Jalsa", "942, 21st Main Road, Banashankari")
    b = c.make_restaurant_id(" jalsa ", "942 21st  main road banashankari")
    assert a == b
    assert a.startswith("r_") and len(a) == 8


def test_restaurant_id_differs_for_chain_branches():  # DATA-42
    assert c.make_restaurant_id("Truffles", "Koramangala") != c.make_restaurant_id(
        "Truffles", "Indiranagar"
    )


def test_normalize_key_folds_accents_and_punctuation():
    assert c.normalize_key("Café, Down-The Alley!") == "cafe down the alley"


# --- ingest transform ----------------------------------------------------------------------


def _raw_row(**overrides):
    row = {
        "url": "https://www.zomato.com/bangalore/x",
        "address": "1 MG Road, Bangalore",
        "name": "Test Place",
        "online_order": "Yes",
        "book_table": "No",
        "rate": "4.1/5",
        "votes": 100,
        "phone": "080 1234",
        "location": "MG Road",
        "rest_type": "Casual Dining, Bar",
        "dish_liked": "Pasta, Pizza",
        "cuisines": "Italian, Pizza",
        "approx_cost(for two people)": "1,200",
        "reviews_list": "[('Rated 4.0', 'RATED\\n  Lovely food and a very friendly staff.')]",
        "menu_item": "[]",
        "listed_in(type)": "Dine-out",
        "listed_in(city)": "MG Road",
    }
    row.update(overrides)
    return row


def test_transform_dedupes_and_merges_listing_types():  # DATA-40, DATA-41
    raw = pd.DataFrame(
        [
            _raw_row(votes=100, rate="4.1/5", **{"listed_in(type)": "Dine-out"}),
            _raw_row(votes=120, rate="4.2 /5", **{"listed_in(type)": "Delivery"}),
            _raw_row(address="1, MG ROAD,  Bangalore", votes=90, **{"listed_in(type)": "Buffet"}),
            _raw_row(name="Other Place", address="2 Church Street", location="Church Street"),
        ]
    )
    df, stats = transform(raw)
    assert stats["raw_rows"] == 4
    assert len(df) == 2
    row = df[df["name"] == "Test Place"].iloc[0]
    assert row["votes"] == 120 and row["rating"] == 4.2  # most-voted row kept
    assert list(row["listing_types"]) == ["Buffet", "Delivery", "Dine-out"]
    assert list(row["cuisines"]) == ["Italian", "Pizza"]
    assert list(row["rest_types"]) == ["Casual Dining", "Bar"]
    assert row["cost_for_two"] == 1200
    assert bool(row["online_order"]) is True and bool(row["book_table"]) is False
    assert list(row["review_snippets"]) == ["Lovely food and a very friendly staff."]
    assert "budget_band" not in df.columns  # computed at load time (CFG-04)


def test_transform_drops_rows_missing_key_fields():  # DATA-45, DATA-46
    raw = pd.DataFrame([_raw_row(), _raw_row(name="No Location", location=None)])
    df, stats = transform(raw)
    assert len(df) == 1
    assert stats["dropped_missing_name_address_location"] == 1


def test_transform_new_and_missing_ratings():  # DATA-03, DATA-04
    raw = pd.DataFrame(
        [
            _raw_row(name="A", rate="NEW"),
            _raw_row(name="B", rate="-"),
            _raw_row(name="C", rate=None),
        ]
    )
    df, _ = transform(raw)
    flags = dict(zip(df["name"], df["is_new"], strict=True))
    assert flags == {"A": True, "B": False, "C": False}
    assert df["rating"].isna().all()


def test_transform_unifies_cuisine_casing():  # DATA-22
    raw = pd.DataFrame(
        [
            _raw_row(name="A", cuisines="Fast Food"),
            _raw_row(name="B", cuisines="Fast Food"),
            _raw_row(name="C", cuisines="Fast food"),
        ]
    )
    df, _ = transform(raw)
    assert {tuple(x) for x in df["cuisines"]} == {("Fast Food",)}


def test_transform_rejects_missing_columns():  # DATA-51
    raw = pd.DataFrame([_raw_row()]).drop(columns=["rate"])
    with pytest.raises(IngestError, match="rate"):
        transform(raw)
