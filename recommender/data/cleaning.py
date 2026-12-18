"""Pure functions that clean raw Zomato values.

Every function accepts messy input (None, NaN, odd strings) and never raises on bad
data: it returns None or an empty value instead. Edge-case IDs refer to edge-case.md.
"""

from __future__ import annotations

import ast
import hashlib
import html
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from typing import Any

# --- Helpers ---------------------------------------------------------------------------

_MOJIBAKE_RUN = re.compile(r"[\u0080-ÿ]{2,}")
_C1_CONTROL = re.compile(r"[\u0080-\u009f]")
_MOJIBAKE_MARKERS = re.compile(r"[ÃÂâ]")
_WHITESPACE = re.compile(r"\s+")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def _undo_double_encoding(run: str) -> str | None:
    """Undo repeated UTF-8 -> Latin-1 mis-decoding. Return None if it can't be undone."""
    current = run
    for _ in range(10):
        try:
            decoded = current.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            break
        if decoded == current:
            break
        current = decoded
    if current is run or _MOJIBAKE_MARKERS.search(current) or _C1_CONTROL.search(current):
        return None
    return current


def _repair_run(match: re.Match[str]) -> str:
    run = match.group()
    if not _MOJIBAKE_MARKERS.search(run):
        return run  # legitimate accented text such as "é" next to "ñ"
    repaired = _undo_double_encoding(run)
    return repaired if repaired is not None else ""


def fix_text(value: Any) -> str | None:
    """Repair garbled encoding, HTML entities and whitespace (DATA-33, DATA-48).

    Garbled stretches that can't be repaired are removed.
    """
    if _is_missing(value):
        return None
    text = html.unescape(str(value))
    text = _MOJIBAKE_RUN.sub(_repair_run, text)
    text = _C1_CONTROL.sub("", text)
    text = unicodedata.normalize("NFC", text)
    text = _WHITESPACE.sub(" ", text).strip()
    return text or None


# --- Field parsers ---------------------------------------------------------------------

_RATE = re.compile(r"^(\d+(?:\.\d+)?)\s*/\s*5$")


def parse_rate(value: Any) -> float | None:
    """`"4.1/5"` or `"4.1 /5"` -> 4.1. `"NEW"`, `"-"`, blank or anything else -> None.

    Values outside 0-5 are treated as invalid (DATA-01 to DATA-06).
    """
    if _is_missing(value):
        return None
    match = _RATE.match(str(value).strip())
    if not match:
        return None
    rating = float(match.group(1))
    return rating if 0 <= rating <= 5 else None


def is_new_rating(value: Any) -> bool:
    """True only for the literal `"NEW"` marker, meaning "not yet rated" (DATA-03, DATA-04)."""
    return isinstance(value, str) and value.strip().upper() == "NEW"


def parse_cost(value: Any) -> int | None:
    """`"800"` -> 800, `"1,200"` -> 1200. Missing, zero, negative or non-numeric -> None."""
    if _is_missing(value):
        return None
    text = str(value).replace(",", "").strip()
    try:
        cost = int(float(text))
    except ValueError:
        return None
    return cost if cost > 0 else None


def parse_bool(value: Any) -> bool | None:
    """`"Yes"` -> True, `"No"` -> False, anything else -> None."""
    if _is_missing(value):
        return None
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "1"}:
        return True
    if text in {"no", "n", "false", "0"}:
        return False
    return None


def split_list(value: Any) -> list[str]:
    """Split a comma-separated cell into clean items (DATA-20, DATA-21, DATA-23).

    Strips whitespace, drops empty items and removes duplicates (case-insensitive),
    keeping the first spelling and the original order. Casing is not changed here,
    because title-casing would turn "BBQ" into "Bbq"; see `canonical_casing`.
    """
    if _is_missing(value):
        return []
    items: list[str] = []
    seen: set[str] = set()
    for raw in str(value).split(","):
        item = fix_text(raw)
        if not item:
            continue
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            items.append(item)
    return items


def canonical_casing(lists: Iterable[Iterable[str]]) -> dict[str, str]:
    """Map each lower-cased term to its most common spelling (DATA-22, DATA-24).

    Ties are broken alphabetically so the result is stable.
    """
    counts: dict[str, Counter[str]] = {}
    for items in lists:
        for item in items:
            counts.setdefault(item.casefold(), Counter())[item] += 1
    return {
        key: sorted(spellings.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for key, spellings in counts.items()
    }


def apply_casing(items: Iterable[str], casing: dict[str, str]) -> list[str]:
    """Rewrite items to their canonical spelling, removing any duplicates this creates."""
    result: list[str] = []
    for item in items:
        canonical = casing.get(item.casefold(), item)
        if canonical not in result:
            result.append(canonical)
    return result


# --- Reviews ---------------------------------------------------------------------------

_RATED_PREFIX = re.compile(r"^\s*RATED\s*", re.IGNORECASE)
_MIN_SNIPPET_LEN = 20


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1]
    space = cut.rfind(" ")
    if space > max_len // 2:
        cut = cut[:space]
    return cut.rstrip(" ,.;:-") + "…"


def extract_review_snippets(value: Any, n: int = 3, max_len: int = 200) -> list[str]:
    """Pull up to `n` short, readable review texts out of the raw `reviews_list` string.

    The raw value looks like `[('Rated 4.0', 'RATED\\n  Great food...'), ...]`.
    Unparseable input gives `[]` (DATA-30 to DATA-34).
    """
    if _is_missing(value) or n <= 0:
        return []
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return []
    if not isinstance(parsed, list | tuple):
        return []

    snippets: list[str] = []
    seen: set[str] = set()
    for entry in parsed:
        if isinstance(entry, list | tuple) and len(entry) >= 2:
            raw_text = entry[1]
        elif isinstance(entry, str):
            raw_text = entry
        else:
            continue
        if not isinstance(raw_text, str):
            continue
        text = fix_text(_RATED_PREFIX.sub("", raw_text))
        if not text or len(text) < _MIN_SNIPPET_LEN:
            continue
        snippet = _truncate(text, max_len)
        key = snippet.casefold()
        if key in seen:
            continue
        seen.add(key)
        snippets.append(snippet)
        if len(snippets) == n:
            break
    return snippets


# --- Derived fields --------------------------------------------------------------------


def budget_band(cost: int | float | None, low_max: int, medium_max: int) -> str | None:
    """Budget band for a cost for two (DATA-14): low <= low_max < medium <= medium_max < high."""
    if cost is None or (isinstance(cost, float) and math.isnan(cost)) or cost <= 0:
        return None
    if cost <= low_max:
        return "low"
    if cost <= medium_max:
        return "medium"
    return "high"


def normalize_key(value: Any) -> str:
    """Lower-case, strip punctuation and collapse spaces, for matching names and addresses."""
    text = fix_text(value) or ""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def make_restaurant_id(name: Any, address: Any, length: int = 6) -> str:
    """Stable short ID such as `r_8f3a1c`, from the normalized name and address (DATA-43)."""
    digest = hashlib.sha1(f"{normalize_key(name)}|{normalize_key(address)}".encode()).hexdigest()
    return f"r_{digest[:length]}"
