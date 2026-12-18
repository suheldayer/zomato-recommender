"""In-memory access to the processed restaurant data.

This is the only module that knows the storage format (architecture.md §4.2).
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from recommender.config import Settings, get_settings
from recommender.data.cleaning import budget_band, normalize_key
from recommender.data.ingest import METADATA_NAME, PARQUET_NAME, file_hash

LIST_COLUMNS = ("rest_types", "cuisines", "dish_liked", "listing_types", "review_snippets")

# Names users may type that are cities, not neighborhoods (edge-case.md IN-04)
CITY_NAMES = {
    "bangalore", "bengaluru", "banglore", "blr", "delhi", "new delhi", "mumbai", "bombay",
    "chennai", "hyderabad", "pune", "kolkata", "calcutta", "noida", "gurgaon", "gurugram",
}  # fmt: skip


class DataNotFoundError(FileNotFoundError):
    """The processed data files are missing or don't belong together."""


class InvalidPreferenceError(ValueError):
    """A preference value isn't in the dataset. Carries suggestions for the user."""

    def __init__(self, field: str, value: str, message: str, suggestions: Sequence[str] = ()):
        super().__init__(message)
        self.field = field
        self.value = value
        self.message = message
        self.suggestions = list(suggestions)


class RestaurantRepository:
    def __init__(self, df: pd.DataFrame, metadata: dict, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._metadata = metadata
        self._df = self._prepare(df)
        self._by_id = self._df.set_index("restaurant_id", drop=False)
        self._locations = sorted(self._df["location"].unique(), key=str.casefold)
        self._location_keys = {normalize_key(loc): loc for loc in self._locations}
        self._cuisines = sorted(
            {c for items in self._df["cuisines"] for c in items}, key=str.casefold
        )
        self._cuisine_keys = {normalize_key(c): c for c in self._cuisines}
        self._rest_types = sorted(
            {t for items in self._df["rest_types"] for t in items}, key=str.casefold
        )

    # --- Construction ------------------------------------------------------------------

    @classmethod
    def load(
        cls, processed_dir: Path | None = None, settings: Settings | None = None
    ) -> RestaurantRepository:
        """Load restaurants.parquet and metadata.json, checking that they belong together."""
        settings = settings or get_settings()
        processed_dir = processed_dir or settings.processed_dir
        parquet_path = processed_dir / PARQUET_NAME
        metadata_path = processed_dir / METADATA_NAME
        missing = [p.name for p in (parquet_path, metadata_path) if not p.exists()]
        if missing:
            raise DataNotFoundError(
                f"Processed data not found in {processed_dir} (missing {', '.join(missing)}). "
                "Run the ingest step first: python -m recommender.data.ingest"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        actual_version = file_hash(parquet_path)
        if metadata.get("dataset_version") != actual_version:  # edge-case.md DATA-55
            raise DataNotFoundError(
                f"{METADATA_NAME} (version {metadata.get('dataset_version')}) doesn't match "
                f"{PARQUET_NAME} (version {actual_version}). Re-run the ingest step."
            )
        return cls(pd.read_parquet(parquet_path), metadata, settings)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for column in LIST_COLUMNS:  # Parquet gives numpy arrays; use plain lists
            df[column] = df[column].map(lambda v: [] if v is None else list(v))
        # Worked out at load time so threshold changes apply without re-ingesting (CFG-04)
        low_max, medium_max = self._settings.budget_low_max, self._settings.budget_medium_max
        df["budget_band"] = df["cost_for_two"].map(
            lambda cost: None if pd.isna(cost) else budget_band(int(cost), low_max, medium_max)
        )
        # Lower-cased sets for fast, exact matching
        df["_cuisine_keys"] = df["cuisines"].map(lambda items: frozenset(map(str.casefold, items)))
        df["_rest_type_keys"] = df["rest_types"].map(
            lambda items: frozenset(map(str.casefold, items))
        )
        df["_listing_keys"] = df["listing_types"].map(
            lambda items: frozenset(map(str.casefold, items))
        )
        return df.reset_index(drop=True)

    # --- Accessors ---------------------------------------------------------------------

    def dataframe(self) -> pd.DataFrame:
        """The full table. Treat as read-only."""
        return self._df

    @property
    def metadata(self) -> dict:
        return self._metadata

    @property
    def dataset_version(self) -> str | None:
        return self._metadata.get("dataset_version")

    @property
    def snapshot_note(self) -> str | None:
        return self._metadata.get("snapshot_note")

    def get_locations(self) -> list[str]:
        return list(self._locations)

    def get_cuisines(self) -> list[str]:
        return list(self._cuisines)

    def get_rest_types(self) -> list[str]:
        return list(self._rest_types)

    def get_by_ids(self, ids: Iterable[str]) -> pd.DataFrame:
        """Rows for the given IDs, in the given order. Unknown IDs are skipped."""
        wanted = [i for i in ids if i in self._by_id.index]
        return self._by_id.loc[wanted].reset_index(drop=True)

    # --- Resolving user input -------------------------------------------------------------

    def resolve_location(self, value: str) -> str:
        """Map user input to a dataset location, ignoring case, spaces and punctuation."""
        key = normalize_key(value)
        if key in self._location_keys:
            return self._location_keys[key]
        if key in CITY_NAMES:
            raise InvalidPreferenceError(
                "location",
                value,
                f"'{value}' is a city. This app covers neighborhoods in Bangalore only; "
                "choose one such as Indiranagar or Koramangala 5th Block.",
                self._suggest(value, self._locations, fallback=["Indiranagar", "Koramangala"]),
            )
        raise InvalidPreferenceError(
            "location",
            value,
            f"Unknown location '{value}'. Choose a Bangalore neighborhood from the list.",
            self._suggest(value, self._locations),
        )

    def resolve_cuisines(self, values: Iterable[str]) -> list[str]:
        """Map user input to dataset cuisines. Raises on the first unknown value."""
        resolved: list[str] = []
        for value in values:
            key = normalize_key(value)
            if key not in self._cuisine_keys:
                raise InvalidPreferenceError(
                    "cuisines",
                    value,
                    f"Unknown cuisine '{value}'.",
                    self._suggest(value, self._cuisines),
                )
            cuisine = self._cuisine_keys[key]
            if cuisine not in resolved:
                resolved.append(cuisine)
        return resolved

    @staticmethod
    def _suggest(value: str, options: Sequence[str], fallback: Sequence[str] = ()) -> list[str]:
        by_key = {normalize_key(o): o for o in options}
        close = difflib.get_close_matches(normalize_key(value), list(by_key), n=5, cutoff=0.6)
        suggestions = [by_key[k] for k in close]
        # Also offer options that contain what was typed ("koramangala" -> its blocks)
        typed = normalize_key(value)
        if typed:
            suggestions += [o for k, o in by_key.items() if typed in k and o not in suggestions]
        if not suggestions:
            suggestions = [o for o in fallback if o in options]
        return suggestions[:5]
