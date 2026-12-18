"""Offline ingest: download the Zomato dataset, clean it, and write processed files.

Run with:  python -m recommender.data.ingest

Outputs (in settings.processed_dir):
  restaurants.parquet  one row per unique restaurant
  metadata.json        locations, cuisines, restaurant types, counts and dataset version

The budget band is not stored: it is worked out when the data is loaded, so changing
the budget thresholds takes effect without re-ingesting (edge-case.md CFG-04).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from recommender.config import get_settings
from recommender.data import cleaning

log = logging.getLogger("recommender.ingest")

DATASET_ID = "ManikaSaini/zomato-restaurant-recommendation"
PARQUET_NAME = "restaurants.parquet"
METADATA_NAME = "metadata.json"
SNAPSHOT_NOTE = (
    "Zomato Bangalore snapshot (Hugging Face: ManikaSaini/zomato-restaurant-recommendation)"
)
DEFAULT_MIN_RESTAURANTS = 5000

RAW_COLUMNS = {
    "name": "name",
    "address": "address",
    "location": "location",
    "rest_type": "rest_type",
    "cuisines": "cuisines",
    "approx_cost(for two people)": "cost_for_two",
    "rate": "rate",
    "votes": "votes",
    "online_order": "online_order",
    "book_table": "book_table",
    "dish_liked": "dish_liked",
    "listed_in(type)": "listing_type",
    "url": "url",
    "reviews_list": "reviews_list",
}

OUTPUT_COLUMNS = [
    "restaurant_id",
    "name",
    "address",
    "location",
    "rest_type",
    "rest_types",
    "cuisines",
    "dish_liked",
    "cost_for_two",
    "rating",
    "is_new",
    "votes",
    "online_order",
    "book_table",
    "listing_types",
    "url",
    "review_snippets",
]


class IngestError(RuntimeError):
    """The ingest run can't produce trustworthy output."""


# --- Load ------------------------------------------------------------------------------


def load_raw(cache_dir: Path) -> pd.DataFrame:
    """Download (or reuse the cached copy of) the dataset as a DataFrame (DATA-50)."""
    from datasets import load_dataset  # imported here: slow, and only needed for ingest

    try:
        dataset = load_dataset(DATASET_ID, split="train", cache_dir=str(cache_dir))
    except Exception as exc:  # network, auth, dataset moved: all fatal for this run
        raise IngestError(f"Could not load {DATASET_ID}: {exc}") from exc
    return dataset.to_pandas()


# --- Transform -------------------------------------------------------------------------


def _null_shares(df: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    shares = {}
    for column in columns:
        series = df[column]
        empty = series.isna() | series.map(lambda v: isinstance(v, list) and len(v) == 0)
        shares[column] = round(float(empty.mean()), 3)
    return shares


def transform(
    raw: pd.DataFrame, snippet_count: int = 3, snippet_len: int = 200
) -> tuple[pd.DataFrame, dict]:
    """Clean, de-duplicate and enrich raw rows. Returns (restaurants, stats)."""
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:  # DATA-51
        raise IngestError(f"Dataset is missing expected columns: {missing}")

    stats: dict = {"raw_rows": len(raw)}
    df = raw[list(RAW_COLUMNS)].rename(columns=RAW_COLUMNS).copy()

    # Text fields
    for column in ("name", "address", "location", "rest_type", "url"):
        df[column] = df[column].map(cleaning.fix_text)

    # DATA-45, DATA-46: rows that can never be shown or matched
    before = len(df)
    df = df.dropna(subset=["name", "address", "location"])
    stats["dropped_missing_name_address_location"] = before - len(df)

    # Typed fields
    df["rating"] = df["rate"].map(cleaning.parse_rate)
    df["is_new"] = df["rate"].map(cleaning.is_new_rating)
    df["cost_for_two"] = df["cost_for_two"].map(cleaning.parse_cost)
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype("int64")
    df["online_order"] = df["online_order"].map(cleaning.parse_bool)
    df["book_table"] = df["book_table"].map(cleaning.parse_bool)
    df["cuisines"] = df["cuisines"].map(cleaning.split_list)
    df["dish_liked"] = df["dish_liked"].map(cleaning.split_list)
    df["rest_types"] = df["rest_type"].map(cleaning.split_list)
    df["listing_type"] = df["listing_type"].map(cleaning.fix_text)
    stats["unparseable_rate_values"] = int(
        (
            df["rate"].notna()
            & df["rating"].isna()
            & ~df["is_new"]
            & ~df["rate"].astype(str).str.strip().isin(["-", ""])
        ).sum()
    )

    # One spelling per cuisine and restaurant type (DATA-22)
    for column in ("cuisines", "rest_types"):
        casing = cleaning.canonical_casing(df[column])
        df[column] = df[column].map(lambda items, c=casing: cleaning.apply_casing(items, c))

    # De-duplicate (DATA-40 to DATA-43): one row per normalized (name, address),
    # keeping the row with the most votes and merging the listing types.
    df["_key"] = (
        df["name"].map(cleaning.normalize_key) + "|" + df["address"].map(cleaning.normalize_key)
    )
    listing_types = (
        df.dropna(subset=["listing_type"])
        .groupby("_key")["listing_type"]
        .agg(lambda s: sorted(set(s)))
    )
    df = df.sort_values(["votes", "name"], ascending=[False, True], kind="stable")
    df = df.drop_duplicates("_key", keep="first").copy()
    df["listing_types"] = (
        df["_key"].map(listing_types).map(lambda v: v if isinstance(v, list) else [])
    )
    stats["unique_restaurants"] = len(df)

    # Review snippets: done after de-duplication because parsing is slow
    df["review_snippets"] = df["reviews_list"].map(
        lambda v: cleaning.extract_review_snippets(v, n=snippet_count, max_len=snippet_len)
    )

    # Stable IDs; lengthen the hash on collision (DATA-44)
    for length in (6, 8, 10, 12):
        ids = [
            cleaning.make_restaurant_id(n, a, length)
            for n, a in zip(df["name"], df["address"], strict=True)
        ]
        if len(set(ids)) == len(ids):
            break
        log.warning("restaurant_id collision at length %d, trying longer IDs", length)
    else:
        raise IngestError("restaurant_id collisions remain even with 12-character hashes")
    df["restaurant_id"] = ids

    df = df[OUTPUT_COLUMNS].sort_values("restaurant_id").reset_index(drop=True)
    df["cost_for_two"] = df["cost_for_two"].astype("Int64")
    df["rating"] = df["rating"].astype("Float64")
    df["online_order"] = df["online_order"].astype("boolean")
    df["book_table"] = df["book_table"].astype("boolean")

    stats["null_shares"] = _null_shares(
        df,
        ["rating", "cost_for_two", "cuisines", "dish_liked", "rest_type", "review_snippets", "url"],
    )
    stats["new_restaurants"] = int(df["is_new"].sum())
    return df, stats


def build_metadata(df: pd.DataFrame, stats: dict, dataset_version: str) -> dict:
    settings = get_settings()

    def vocabulary(column: str) -> list[str]:
        return sorted({item for items in df[column] for item in items}, key=str.casefold)

    return {
        "dataset_version": dataset_version,
        "source": DATASET_ID,
        "snapshot_note": SNAPSHOT_NOTE,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "restaurant_count": len(df),
        "locations": sorted(df["location"].unique(), key=str.casefold),
        "cuisines": vocabulary("cuisines"),
        "rest_types": vocabulary("rest_types"),
        "budget_thresholds_at_ingest": {
            "low_max": settings.budget_low_max,
            "medium_max": settings.budget_medium_max,
        },
        "stats": stats,
    }


# --- Write -----------------------------------------------------------------------------


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


def write_outputs(df: pd.DataFrame, stats: dict, out_dir: Path) -> dict:
    """Write both files via temporary names, then rename (DATA-54, DATA-55)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_tmp = out_dir / f".{PARQUET_NAME}.tmp"
    metadata_tmp = out_dir / f".{METADATA_NAME}.tmp"

    df.to_parquet(parquet_tmp, index=False)
    dataset_version = file_hash(parquet_tmp)
    metadata = build_metadata(df, stats, dataset_version)
    metadata_tmp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    os.replace(parquet_tmp, out_dir / PARQUET_NAME)
    os.replace(metadata_tmp, out_dir / METADATA_NAME)
    return metadata


# --- CLI -------------------------------------------------------------------------------


def run(min_restaurants: int = DEFAULT_MIN_RESTAURANTS) -> dict:
    settings = get_settings()
    log.info("Loading %s", DATASET_ID)
    raw = load_raw(settings.raw_dir / "hf_cache")
    log.info("Loaded %d raw rows", len(raw))

    df, stats = transform(raw)
    log.info(
        "Dropped %d rows missing name, address or location",
        stats["dropped_missing_name_address_location"],
    )
    log.info("Unparseable rating values: %d", stats["unparseable_rate_values"])
    log.info("Unique restaurants after de-duplication: %d", stats["unique_restaurants"])
    log.info("Share of empty values per column: %s", stats["null_shares"])

    if len(df) < min_restaurants:  # DATA-52
        raise IngestError(
            f"Only {len(df)} restaurants after cleaning (minimum {min_restaurants}); "
            "not writing output"
        )

    metadata = write_outputs(df, stats, settings.processed_dir)
    log.info(
        "Wrote %d restaurants, %d locations, %d cuisines to %s (dataset_version %s)",
        metadata["restaurant_count"],
        len(metadata["locations"]),
        len(metadata["cuisines"]),
        settings.processed_dir,
        metadata["dataset_version"],
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and clean the Zomato dataset.")
    parser.add_argument("--min-restaurants", type=int, default=DEFAULT_MIN_RESTAURANTS)
    args = parser.parse_args(argv)
    # Only this project logs at INFO; third-party libraries (HTTP requests etc.) only warn.
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("recommender").setLevel(logging.INFO)
    try:
        run(args.min_restaurants)
    except IngestError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
