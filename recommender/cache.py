"""In-memory response cache (architecture.md §9, edge-case.md §6).

Each API process has its own cache (CACHE-07). Entries expire after `ttl_s` seconds, and
the least recently used entry is evicted once `max_entries` is reached (CACHE-06).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar

from recommender.config import Settings
from recommender.models import UserPreferences

V = TypeVar("V")


class TTLCache(Generic[V]):
    def __init__(self, ttl_s: float, max_entries: int, clock: Callable[[], float] = time.monotonic):
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()  # the API serves requests from worker threads
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.ttl_s > 0 and self.max_entries > 0

    def get(self, key: str) -> V | None:
        if not self.enabled:
            return None
        with self._lock:
            item = self._items.get(key)
            if item is None or item[0] <= self._clock():
                if item is not None:
                    del self._items[key]
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return item[1]

    def set(self, key: str, value: V) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._items[key] = (self._clock() + self.ttl_s, value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def cache_key(
    prefs: UserPreferences, settings: Settings, dataset_version: str | None, prompt_version: str
) -> str:
    """A hash of the normalized preferences and everything else that shapes the answer.

    Cuisine order and casing, and whitespace or casing in the free text, don't change the
    key (CACHE-01, CACHE-02). Model, effort, prompt, data and retrieval settings do (CACHE-05).
    """
    data = {
        "location": _norm(prefs.location),
        "budget": prefs.budget.value if prefs.budget else None,
        "cuisines": sorted({_norm(c) for c in prefs.cuisines}),
        "min_rating": prefs.min_rating,
        "extras": _norm(prefs.additional_preferences),
        "online_order": prefs.online_order,
        "book_table": prefs.book_table,
        "top_k": prefs.top_k,
        "model": settings.llm_model,
        "effort": settings.llm_effort,
        "prompt_version": prompt_version,
        "dataset_version": dataset_version,
        "max_candidates": settings.max_candidates,
        "budget_bands": [settings.budget_low_max, settings.budget_medium_max],
    }
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
