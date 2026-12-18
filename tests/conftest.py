"""Shared fixtures: a small hand-made restaurant table (no network, no real data)."""

import pandas as pd
import pytest

from recommender.config import Settings
from recommender.data.repository import RestaurantRepository


def make_restaurant(rid, name, location="Indiranagar", **overrides):
    row = {
        "restaurant_id": rid,
        "name": name,
        "address": f"{name} street, {location}",
        "location": location,
        "rest_type": "Casual Dining",
        "rest_types": ["Casual Dining"],
        "cuisines": ["Italian"],
        "dish_liked": [],
        "cost_for_two": 1000,
        "rating": 4.0,
        "is_new": False,
        "votes": 100,
        "online_order": True,
        "book_table": False,
        "listing_types": ["Dine-out"],
        "url": f"https://www.zomato.com/bangalore/{rid}",
        "review_snippets": [],
    }
    row.update(overrides)
    if "rest_type" in overrides and "rest_types" not in overrides:
        row["rest_types"] = [t.strip() for t in overrides["rest_type"].split(",")]
    return row


# About 20 rows, designed so each filter and relaxation step can be tested on its own.
FIXTURE_ROWS = [
    # Indiranagar Italian, medium budget (cost 501–1500)
    make_restaurant("r_it01", "Alpha Trattoria", rating=4.6, votes=3000, cost_for_two=1500),
    make_restaurant("r_it02", "Beta Pizzeria", rating=4.4, votes=800, cost_for_two=1200,
                    cuisines=["Italian", "Pizza"]),
    make_restaurant("r_it03", "Gamma Pasta", rating=4.1, votes=200, cost_for_two=501),
    make_restaurant("r_it04", "Delta Osteria", rating=3.6, votes=50, cost_for_two=900),
    # Indiranagar Italian, other budgets
    make_restaurant("r_it05", "Epsilon Slice", rating=4.2, votes=400, cost_for_two=500),  # low edge
    make_restaurant("r_it06", "Zeta Fine", rating=4.8, votes=1200, cost_for_two=1501,  # high edge
                    rest_type="Fine Dining", book_table=True),
    make_restaurant("r_it07", "Eta New", rating=None, is_new=True, votes=0, cost_for_two=800),
    make_restaurant("r_it08", "Theta NoCost", rating=4.5, votes=300, cost_for_two=None),
    # Indiranagar, other cuisines and types
    make_restaurant("r_ch01", "Iota Wok", cuisines=["Chinese"], rating=4.3, votes=900,
                    cost_for_two=600),
    make_restaurant("r_ch02", "Kappa Indo", cuisines=["Indo-Chinese"], rating=4.4, votes=500,
                    cost_for_two=700),
    make_restaurant("r_cf01", "Lambda Cafe", cuisines=["Cafe", "Italian"], rest_type="Cafe",
                    rating=4.5, votes=2000, cost_for_two=600, online_order=False),
    make_restaurant("r_pb01", "Mu Pub", cuisines=["Continental"], rest_type="Pub, Bar",
                    rating=4.2, votes=1500, cost_for_two=1400, book_table=True,
                    listing_types=["Drinks & nightlife", "Pubs and bars"]),
    make_restaurant("r_bf01", "Nu Buffet", cuisines=["North Indian"], rating=4.0, votes=700,
                    cost_for_two=1100, listing_types=["Buffet", "Dine-out"]),
    make_restaurant("r_eq01", "Xi Equal", cuisines=["Thai"], rating=4.0, votes=100,
                    cost_for_two=1000),
    make_restaurant("r_eq02", "Omicron Equal", cuisines=["Thai"], rating=4.0, votes=100,
                    cost_for_two=1000),
    # Other neighborhoods
    make_restaurant("r_ko01", "Pi Koramangala", location="Koramangala 5th Block", rating=4.7,
                    votes=5000),
    make_restaurant("r_ko02", "Rho Koramangala", location="Koramangala 5th Block", rating=3.9,
                    votes=100, cuisines=["Sushi"]),
    make_restaurant("r_ul01", "Sigma Ulsoor", location="Ulsoor", rating=4.6, votes=900),
    make_restaurant("r_bt01", "Tau BTM", location="BTM", rating=3.2, votes=30, cost_for_two=300,
                    cuisines=["Biryani"]),
    make_restaurant("r_wb01", "Upsilon West", location="West Bangalore", rating=4.0, votes=40),
]  # fmt: skip


@pytest.fixture
def settings():
    return Settings(_env_file=None)


@pytest.fixture
def restaurants_df():
    df = pd.DataFrame(FIXTURE_ROWS)
    df["cost_for_two"] = df["cost_for_two"].astype("Int64")
    df["rating"] = df["rating"].astype("Float64")
    df["online_order"] = df["online_order"].astype("boolean")
    df["book_table"] = df["book_table"].astype("boolean")
    return df


@pytest.fixture
def repo(restaurants_df, settings):
    metadata = {"dataset_version": "test", "snapshot_note": "Test snapshot"}
    return RestaurantRepository(restaurants_df, metadata, settings)
