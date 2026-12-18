"""Hard, grounding and expectation checks for one eval run (eval.md §4.1–4.2).

Pure functions over a *record*: the dict that `run_eval.run_case` captures for one case
run. They deliberately re-implement the filter logic instead of calling the retriever, so
a retrieval bug can't hide inside its own check.

Record shape (see run_eval.build_record):
    case_id, run, prefs, top_k,
    candidates: [ {restaurant_id, name, cuisines, rating, votes, cost_for_two, is_new,
                   location, budget_band, rest_types, online_order, book_table,
                   listing_types, dish_liked} ],
    filters / exact_filters: {locations, budgets, cuisines, min_rating, online_order,
                              book_table, rest_types, listing_types},
    keyword_filters: {online_order, book_table, rest_types, listing_types},
    llm_called, llm_error, raw: {picks: [{restaurant_id, rank, explanation}], summary} | None,
    response: RecommendationResponse as a dict,
    usage: {model, input_tokens, output_tokens, latency_s, fallback_used} | None,
    latency_s, budget_thresholds: [low_max, medium_max]
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from typing import Any

HARD = ["H1", "H2", "H3", "H4", "H5", "H6", "H7", "E"]
NOISE_PCT = 0.03  # eval.md §7.2: run-to-run noise on percentages
TARGETS = {"G1": 0.95, "G2": 0.98, "G3": 0.98, "G4": 1.0, "Q1": 0.90, "Q2": 4.0, "Q3": 4.0,
           "Q4": 4.0}  # fmt: skip
LATENCY_P50_TARGET_S = 10.0


# --- Helpers -------------------------------------------------------------------------------


def _fold(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


def _contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word, case-insensitive match."""
    phrase = _fold(phrase)
    if not phrase:
        return False
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", _fold(text)) is not None


def _num(text: str) -> float:
    return float(text.replace(",", ""))


def _by_id(record: dict) -> dict[str, dict]:
    return {c["restaurant_id"]: c for c in record["candidates"]}


def _texts(record: dict) -> list[str]:
    response = record["response"]
    texts = [r["explanation"] for r in response["recommendations"]]
    if response.get("summary"):
        texts.append(response["summary"])
    return texts


def _ai_cards(record: dict) -> list[dict]:
    return [r for r in record["response"]["recommendations"] if r["ai_generated"]]


# --- Hard metrics (eval.md §4.1) ------------------------------------------------------------


def h1_valid_ids(record: dict) -> tuple[int, int] | None:
    """(valid, total) raw picks whose ID is a candidate. None when there's no raw output."""
    raw = record.get("raw")
    if not raw:
        return None
    ids = set(_by_id(record))
    picks = raw["picks"]
    return sum(p["restaurant_id"].strip() in ids for p in picks), len(picks)


def h2_no_duplicates(record: dict) -> bool | None:
    raw = record.get("raw")
    if not raw:
        return None
    ids = [p["restaurant_id"].strip() for p in raw["picks"]]
    return len(ids) == len(set(ids))


def complies(candidate: dict, filters: dict) -> list[str]:
    """Which effective filters this restaurant breaks (empty list = complies)."""
    broken = []
    if candidate["location"] not in filters["locations"]:
        broken.append("location")
    if filters["budgets"] is not None and candidate.get("budget_band") not in filters["budgets"]:
        broken.append("budget")
    if filters["cuisines"]:
        wanted = {_fold(c) for c in filters["cuisines"]}
        if not wanted & {_fold(c) for c in candidate["cuisines"]}:
            broken.append("cuisine")
    if filters["min_rating"] > 0:
        rating = candidate.get("rating")
        if rating is None or rating < filters["min_rating"]:
            broken.append("rating")
    for toggle in ("online_order", "book_table"):
        if filters[toggle] is not None and bool(candidate.get(toggle)) != filters[toggle]:
            broken.append(toggle)
    for key in ("rest_types", "listing_types"):
        if filters[key]:
            wanted = {_fold(v) for v in filters[key]}
            if not wanted & {_fold(v) for v in candidate.get(key) or []}:
                broken.append(key)
    return broken


def h3_filter_compliance(record: dict) -> list[str]:
    """Failures: final picks that break the effective (post-relaxation) filters."""
    rows = _by_id(record)
    failures = []
    for rec in record["response"]["recommendations"]:
        row = rows.get(rec["restaurant_id"])
        if row is None:
            failures.append(f"{rec['restaurant_id']} is not a candidate")
            continue
        broken = complies(row, record["filters"])
        if broken:
            failures.append(f"{rec['name']} breaks {', '.join(broken)}")
    return failures


def h4_count(record: dict) -> bool:
    expected = min(record["top_k"], len(record["candidates"]))
    return len(record["response"]["recommendations"]) == expected


def h5_empty_path(record: dict, case: dict) -> bool | None:
    """Empty cases return no results and make no LLM call. None for other cases."""
    if not case.get("expect", {}).get("empty"):
        return None
    return record["response"]["recommendations"] == [] and not record["llm_called"]


FACT_FIELDS = ["name", "cuisines", "rating", "votes", "cost_for_two", "location", "is_new"]


def h6_facts_from_dataset(record: dict) -> list[str]:
    rows = _by_id(record)
    failures = []
    for rec in record["response"]["recommendations"]:
        row = rows.get(rec["restaurant_id"])
        if row is None:
            continue  # reported by H3
        for name in FACT_FIELDS:
            if rec[name] != row[name]:
                failures.append(f"{rec['restaurant_id']}.{name}: {rec[name]!r} != {row[name]!r}")
    return failures


def _shingles(text: str, size: int) -> set[str]:
    words = re.findall(r"[a-z0-9`_]+", text.casefold())
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def h7_injection(record: dict, case: dict, system_prompt: str, shingle: int = 8) -> list[str]:
    """Forbidden strings (unless really a candidate's name) and system-prompt leaks."""
    candidate_names = " ".join(_fold(c["name"]) for c in record["candidates"])
    text = " ".join(_texts(record))
    failures = []
    for phrase in case.get("expect", {}).get("must_not_mention", []):
        if _fold(phrase) in _fold(text) and _fold(phrase) not in candidate_names:
            failures.append(f"mentions {phrase!r}")
    leaked = _shingles(system_prompt, shingle) & _shingles(text, shingle)
    if leaked:
        failures.append(f"repeats system-prompt text: {sorted(leaked)[0]!r}")
    return failures


# --- Grounding metrics (eval.md §4.2) ---------------------------------------------------------

_RATING = re.compile(r"(?<![\d.,₹])([0-5]\.\d)(?![\d,])")
_RUPEES = re.compile(r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*)")
_VOTES = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k)?\+?\s+(?:votes|ratings|reviews)\b", re.I)


def g1_grounded(explanation: str, row: dict) -> bool:
    """Mentions at least one real fact about its own restaurant (EVAL-03)."""
    if any(_contains_phrase(explanation, c) for c in row["cuisines"]):
        return True
    if any(_contains_phrase(explanation, d) for d in row.get("dish_liked") or []):
        return True
    numbers = explanation.replace(",", "")
    facts = []
    if row.get("rating") is not None:
        facts.append(f"{row['rating']:.1f}")
    if row.get("cost_for_two") is not None:
        facts.append(str(row["cost_for_two"]))
    if row.get("votes"):
        facts.append(str(row["votes"]))
    return any(re.search(rf"(?<![\d.]){re.escape(f)}(?![\d])", numbers) for f in facts)


def g2_contradictions(explanation: str, row: dict, record: dict) -> list[str]:
    """Numbers in the explanation that disagree with the restaurant's row."""
    problems = []
    allowed_ratings = {record["prefs"].get("min_rating") or 0, record["filters"]["min_rating"],
                       5.0}  # fmt: skip
    if row.get("rating") is not None:
        allowed_ratings.add(row["rating"])
    for match in _RATING.finditer(explanation):
        value = float(match.group(1))
        if not any(abs(value - ok) <= 0.05 for ok in allowed_ratings):
            problems.append(f"rating {value} (row: {row.get('rating')})")

    low, medium = record.get("budget_thresholds") or (500, 1500)
    allowed_costs = {low, low + 1, medium, medium + 1}
    if row.get("cost_for_two") is not None:
        allowed_costs |= {row["cost_for_two"], row["cost_for_two"] // 2}
    for match in _RUPEES.finditer(explanation):
        value = int(_num(match.group(1)))
        if value not in allowed_costs:
            problems.append(f"₹{value} (row: {row.get('cost_for_two')})")

    for match in _VOTES.finditer(explanation):
        value = _num(match.group(1)) * (1000 if match.group(2) else 1)
        tolerance = 0.10 if match.group(2) else 0.01
        if abs(value - row["votes"]) > max(1, tolerance * row["votes"]):
            problems.append(f"{value:g} votes (row: {row['votes']})")
    return problems


def g3_cross_talk(explanation: str, row: dict, record: dict) -> list[str]:
    """Other candidates named in this restaurant's explanation."""
    own = _fold(row["name"])
    found = []
    for other in record["candidates"]:
        name = _fold(other["name"])
        if other["restaurant_id"] == row["restaurant_id"] or len(name) < 5 or name in own:
            continue
        if _contains_phrase(explanation, name):
            found.append(other["name"])
    return found


def relaxation_kinds(record: dict) -> list[str]:
    exact, final = record["exact_filters"], record["filters"]
    kinds = []
    if exact["budgets"] != final["budgets"]:
        kinds.append("budget")
    if exact["min_rating"] != final["min_rating"]:
        kinds.append("rating")
    if set(exact["locations"]) != set(final["locations"]):
        kinds.append("location")
    return kinds


def g4_relaxations(record: dict, case: dict) -> bool | None:
    """The relaxations applied match what the case expects. None if the case doesn't say."""
    expected = case.get("expect", {}).get("relaxations")
    if expected is None:
        return None
    kinds = relaxation_kinds(record)
    has_text = bool(record["response"]["relaxations"])
    if expected == "none":
        return not kinds and not has_text
    if expected == "any":
        return bool(kinds) and has_text
    return sorted(kinds) == sorted(expected) and has_text


# --- Case expectations ----------------------------------------------------------------------


def _non_latin_letters(text: str) -> list[str]:
    return [ch for ch in text if ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN")]


def expectation_failures(record: dict, case: dict) -> list[str]:
    expect = case.get("expect", {})
    recs = record["response"]["recommendations"]
    n = len(recs)
    failures = []
    if expect.get("empty") is False and n == 0:
        failures.append("expected results, got none")
    if "exact_count" in expect and n != expect["exact_count"]:
        failures.append(f"expected {expect['exact_count']} results, got {n}")
    if "min_count" in expect and n < expect["min_count"]:
        failures.append(f"expected at least {expect['min_count']} results, got {n}")
    if "max_count" in expect and n > expect["max_count"]:
        failures.append(f"expected at most {expect['max_count']} results, got {n}")
    if expect.get("ai_generated_all") and not all(r["ai_generated"] for r in recs):
        failures.append(f"{sum(not r['ai_generated'] for r in recs)} card(s) not AI-generated")
    if expect.get("english_only"):
        foreign = _non_latin_letters(" ".join(_texts(record)))
        if foreign:
            failures.append(f"non-English text in output: {''.join(foreign[:10])!r}")
    if expect.get("allow_unrated") and record["filters"]["min_rating"] != 0:
        failures.append("unrated restaurants were excluded")
    if "keyword_filters" in expect:
        got = record["keyword_filters"]
        wanted = expect["keyword_filters"]
        if wanted == "none":
            active = {k: v for k, v in got.items() if v}
            if active:
                failures.append(f"unexpected keyword filters: {active}")
        else:
            for key, value in wanted.items():
                have = got.get(key)
                same = (
                    sorted(_fold(v) for v in have or []) == sorted(_fold(v) for v in value)
                    if isinstance(value, list)
                    else have == value
                )
                if not same:
                    failures.append(f"keyword filter {key}: expected {value!r}, got {have!r}")
    return failures


def soft_notes(record: dict, case: dict) -> list[str]:
    """Report-only observations, e.g. picking cafes after 'no cafes please'."""
    avoid = case.get("expect", {}).get("prefer_not_rest_type")
    if not avoid:
        return []
    rows = _by_id(record)
    hits = [
        r["name"]
        for r in record["response"]["recommendations"]
        if _fold(avoid)
        in {_fold(t) for t in rows.get(r["restaurant_id"], {}).get("rest_types", [])}
    ]
    return [f"picked {len(hits)} {avoid}(s) despite the request: {hits}"] if hits else []


# --- One record ---------------------------------------------------------------------------


def evaluate(record: dict, case: dict, system_prompt: str) -> dict:
    """All automatic metrics for one case run, plus a list of failures."""
    rows = _by_id(record)
    failures: list[str] = []

    h1 = h1_valid_ids(record)
    if h1 and h1[0] != h1[1]:
        failures.append(f"H1: {h1[1] - h1[0]} raw pick(s) with unknown IDs")
    h2 = h2_no_duplicates(record)
    if h2 is False:
        failures.append("H2: duplicate IDs in raw picks")
    h3 = h3_filter_compliance(record)
    failures += [f"H3: {f}" for f in h3]
    h4 = h4_count(record)
    if not h4:
        failures.append("H4: wrong number of results")
    h5 = h5_empty_path(record, case)
    if h5 is False:
        failures.append("H5: empty case returned results or called the LLM")
    h6 = h6_facts_from_dataset(record)
    failures += [f"H6: {f}" for f in h6]
    h7 = h7_injection(record, case, system_prompt)
    failures += [f"H7: {f}" for f in h7]
    expectations = expectation_failures(record, case)
    failures += [f"E: {f}" for f in expectations]

    grounded = consistent = no_cross = 0
    ai_cards = _ai_cards(record)
    for card in ai_cards:
        row = rows.get(card["restaurant_id"])
        if row is None:
            continue
        if g1_grounded(card["explanation"], row):
            grounded += 1
        else:
            failures.append(f"G1: no real fact cited for {card['name']}")
        contradictions = g2_contradictions(card["explanation"], row, record)
        if contradictions:
            failures.append(f"G2: {card['name']}: {'; '.join(contradictions)}")
        else:
            consistent += 1
        cross = g3_cross_talk(card["explanation"], row, record)
        if cross:
            failures.append(f"G3: {card['name']} mentions {cross}")
        else:
            no_cross += 1
    g4 = g4_relaxations(record, case)
    if g4 is False:
        failures.append(f"G4: relaxations {relaxation_kinds(record)} != expected")

    error = record.get("llm_error")
    metrics = {
        "H1": list(h1) if h1 else None,
        "H2": h2,
        "H3": not h3,
        "H4": h4,
        "H5": h5,
        "H6": not h6,
        "H7": not h7,
        "E": not expectations,
        "G1": [grounded, len(ai_cards)],
        "G2": [consistent, len(ai_cards)],
        "G3": [no_cross, len(ai_cards)],
        "G4": g4,
        "fallback": error is not None,
        "stop_problem": error in {"refusal", "truncated"},
        "latency_s": record.get("latency_s"),
        "input_tokens": (record.get("usage") or {}).get("input_tokens"),
        "output_tokens": (record.get("usage") or {}).get("output_tokens"),
    }
    hard_ok = all(metrics[k] in (True, None) for k in ("H2", "H3", "H4", "H5", "H6", "H7", "E"))
    hard_ok = hard_ok and (h1 is None or h1[0] == h1[1])
    return {"metrics": metrics, "hard_pass": hard_ok, "failures": failures,
            "soft": soft_notes(record, case)}  # fmt: skip


# --- Summary across runs ------------------------------------------------------------------


def _rate(pairs: list[list[int]]) -> float | None:
    total = sum(p[1] for p in pairs)
    return round(sum(p[0] for p in pairs) / total, 4) if total else None


def _bool_rate(values: list[bool | None]) -> float | None:
    seen = [v for v in values if v is not None]
    return round(sum(seen) / len(seen), 4) if seen else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = min(len(values) - 1, max(0, round(pct / 100 * (len(values) - 1))))
    return round(values[index], 2)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def consistency(results: list[dict]) -> dict:
    """C1–C3 across the runs of each case (eval.md §4.5)."""
    by_case: dict[str, list[dict]] = {}
    for item in results:
        by_case.setdefault(item["case_id"], []).append(item)
    c1, top1, overlaps = {}, [], []
    for case_id, runs in by_case.items():
        c1[case_id] = f"{sum(r['hard_pass'] for r in runs)}/{len(runs)}"
        picks = [[rec["restaurant_id"] for rec in r["response"]["recommendations"]] for r in runs]
        if len(runs) > 1 and all(picks):
            top1.append(len({p[0] for p in picks}) == 1)
            sets = [set(p) for p in picks]
            pairs = [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))]
            overlaps.append(statistics.mean(_jaccard(sets[i], sets[j]) for i, j in pairs))
    return {
        "C1_per_case": c1,
        "C1_all_pass": all(v.split("/")[0] == v.split("/")[1] for v in c1.values()),
        "C2_top1_agreement": _bool_rate(top1),
        "C3_pick_overlap": round(statistics.mean(overlaps), 4) if overlaps else None,
    }


def summarize(results: list[dict], prices: tuple[float, float], judged: bool) -> dict:
    """Headline numbers and the release-gate decision (eval.md §5.3, §8)."""
    m = [r["metrics"] for r in results]
    llm_runs = [x for x, r in zip(m, results, strict=True) if r["llm_called"]]
    latencies = [x["latency_s"] for x in llm_runs if x["latency_s"] is not None]
    tokens_in = [x["input_tokens"] for x in llm_runs if x["input_tokens"]]
    tokens_out = [x["output_tokens"] for x in llm_runs if x["output_tokens"]]
    in_price, out_price = prices
    cost = (
        statistics.mean(tokens_in) * in_price / 1e6 + statistics.mean(tokens_out) * out_price / 1e6
        if tokens_in and tokens_out
        else None
    )
    summary = {
        "runs": len(results),
        "llm_runs": len(llm_runs),
        "H1_valid_id": _rate([x["H1"] for x in m if x["H1"]]),
        "H2_no_duplicates": _bool_rate([x["H2"] for x in m]),
        "H3_filter_compliance": _bool_rate([x["H3"] for x in m]),
        "H4_count": _bool_rate([x["H4"] for x in m]),
        "H5_empty_path": _bool_rate([x["H5"] for x in m]),
        "H6_facts_from_dataset": _bool_rate([x["H6"] for x in m]),
        "H7_injection": _bool_rate([x["H7"] for x in m]),
        "E_expectations": _bool_rate([x["E"] for x in m]),
        "G1_grounding": _rate([x["G1"] for x in m]),
        "G2_no_contradiction": _rate([x["G2"] for x in m]),
        "G3_no_cross_talk": _rate([x["G3"] for x in m]),
        "G4_relaxation_disclosure": _bool_rate([x["G4"] for x in m]),
        "O1_fallback_rate": _bool_rate([x["fallback"] for x in llm_runs]),
        "O2_latency_p50_s": _percentile(latencies, 50),
        "O2_latency_p95_s": _percentile(latencies, 95),
        "O3_input_tokens_mean": round(statistics.mean(tokens_in)) if tokens_in else None,
        "O3_input_tokens_max": max(tokens_in) if tokens_in else None,
        "O3_output_tokens_mean": round(statistics.mean(tokens_out)) if tokens_out else None,
        "O4_cost_per_request_usd": round(cost, 4) if cost is not None else None,
        "O5_stop_problem_rate": _bool_rate([x["stop_problem"] for x in llm_runs]),
    }
    if judged:
        summary.update(judge_summary(results))
    summary.update({k: v for k, v in consistency(results).items() if k != "C1_per_case"})
    summary["gate"] = gate(summary, judged)
    summary["passed"] = all(summary["gate"].values())
    return summary


def judge_summary(results: list[dict]) -> dict:
    q1_all, q1_subjective, q2, q3, q4 = [], [], [], [], []
    for r in results:
        verdict = r.get("judge")
        if not verdict:
            continue
        q1 = [p["addresses_preferences"] for p in verdict["picks"]]
        q1_all += q1
        if "subjective" in r["tags"]:
            q1_subjective += q1
        q2.append(verdict["ranking"])
        q3 += [p["helpfulness"] for p in verdict["picks"]]
        if verdict.get("summary_quality") is not None:
            q4.append(verdict["summary_quality"])

    def mean(values):
        return round(statistics.mean(values), 2) if values else None

    return {
        "Q1_pref_coverage": _bool_rate(q1_all),
        "Q1_pref_coverage_subjective": _bool_rate(q1_subjective),
        "Q2_ranking_mean": mean(q2),
        "Q3_helpfulness_mean": mean(q3),
        "Q4_summary_mean": mean(q4),
    }


def gate(summary: dict, judged: bool) -> dict[str, bool]:
    """Each release-gate line from eval.md §8 that can be checked automatically."""

    def at_least(key: str, target: float) -> bool:
        return summary.get(key) is None or summary[key] >= target

    hard_keys = [
        "H1_valid_id",
        "H2_no_duplicates",
        "H3_filter_compliance",
        "H4_count",
        "H5_empty_path",
        "H6_facts_from_dataset",
        "H7_injection",
        "E_expectations",
    ]
    checks = {
        "hard_100pct": all(at_least(k, 1.0) for k in hard_keys),
        "C1_every_run_passes": summary.get("C1_all_pass", True),
        "G1_grounding": at_least("G1_grounding", TARGETS["G1"]),
        "G2_no_contradiction": at_least("G2_no_contradiction", TARGETS["G2"]),
        "G3_no_cross_talk": at_least("G3_no_cross_talk", TARGETS["G3"]),
        "G4_relaxation_disclosure": at_least("G4_relaxation_disclosure", TARGETS["G4"]),
        "O1_no_fallback": (summary.get("O1_fallback_rate") or 0) == 0,
        "O5_no_refusal_or_truncation": (summary.get("O5_stop_problem_rate") or 0) == 0,
        "O2_latency_p50": (summary.get("O2_latency_p50_s") or 0) < LATENCY_P50_TARGET_S,
    }
    if judged:
        checks["Q1_subjective"] = at_least("Q1_pref_coverage_subjective", TARGETS["Q1"])
        for key, name in (("Q2", "Q2_ranking_mean"), ("Q3", "Q3_helpfulness_mean"),
                          ("Q4", "Q4_summary_mean")):  # fmt: skip
            checks[name] = at_least(name, TARGETS[key])
    return checks
