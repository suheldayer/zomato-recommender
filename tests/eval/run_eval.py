"""Eval runner (eval.md §5.2).

    python -m tests.eval.run_eval --dry-run          # cases, calls and estimated cost; free
    python -m tests.eval.run_eval --no-judge         # hard + grounding metrics only
    python -m tests.eval.run_eval --split all        # full run with the judge

Every non-dry run calls the real LLM and costs money. The runner prints the estimate and
asks before starting unless --yes is passed (EVAL-05).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from recommender.config import Settings
from recommender.data.repository import InvalidPreferenceError, RestaurantRepository
from recommender.llm.factory import create_llm_client
from recommender.llm.prompt import PROMPT_VERSION, SYSTEM_PROMPT, build_payload
from recommender.models import UserPreferences
from recommender.retrieval import Filters, KeywordFilters
from recommender.service import MISCONFIGURED_REASONS, RecommendationService, Trace
from tests.eval import checks

EVAL_DIR = Path(__file__).parent
DEFAULT_CASES = EVAL_DIR / "cases.yaml"
RESULTS_DIR = EVAL_DIR / "results"

# $ per million tokens (input, output); thinking is billed as output. eval.md §6
PRICES = {"claude-opus-5-5": (4.0, 20.0)}
CHARS_PER_TOKEN = 3.5  # rough, for the pre-run estimate only
EST_OUTPUT_TOKENS = 2500  # recommendation call, including thinking, at medium effort
EST_JUDGE_EXTRA_INPUT = 1000
EST_JUDGE_OUTPUT_TOKENS = 1500
REVIEW_SAMPLE = 10


# --- Cases ---------------------------------------------------------------------------------


def load_cases(path: Path, split: str = "dev", tags: list[str] | None = None) -> list[dict]:
    cases = yaml.safe_load(path.read_text(encoding="utf-8"))
    ids = [c["id"] for c in cases]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
    if split != "all":
        cases = [c for c in cases if c.get("split", "dev") == split]
    if tags:
        cases = [c for c in cases if set(tags) & set(c.get("tags", []))]
    return cases


def validate_cases(cases: list[dict], repo: RestaurantRepository) -> list[str]:
    """Every location and cuisine must exist in the data (eval.md §3.1)."""
    errors = []
    for case in cases:
        try:
            prefs = UserPreferences(**case["prefs"])
            repo.resolve_location(prefs.location)
            repo.resolve_cuisines(prefs.cuisines)
        except InvalidPreferenceError as exc:
            errors.append(f"{case['id']}: {exc.message} Suggestions: {exc.suggestions}")
        except Exception as exc:  # pydantic errors and missing keys
            errors.append(f"{case['id']}: {exc}")
    return errors


# --- Records -------------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """pandas / numpy values to plain JSON values."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    return value


CANDIDATE_FIELDS = ["restaurant_id", "name", "cuisines", "rating", "votes", "cost_for_two",
                    "is_new", "location", "budget_band", "rest_types", "online_order",
                    "book_table", "listing_types", "dish_liked", "review_snippets",
                    "matched_exactly"]  # fmt: skip


def candidate_record(row: pd.Series) -> dict:
    data = {name: _plain(row.get(name)) for name in CANDIDATE_FIELDS}
    for name in ("cuisines", "rest_types", "listing_types", "dish_liked", "review_snippets"):
        data[name] = list(data[name] or [])
    data["votes"] = int(data["votes"] or 0)
    data["is_new"] = bool(data["is_new"])
    return data


def filters_record(f: Filters) -> dict:
    return {
        "locations": sorted(f.locations),
        "budgets": sorted(f.budgets) if f.budgets is not None else None,
        "cuisines": list(f.cuisines),
        "min_rating": float(f.min_rating),
        "online_order": f.online_order,
        "book_table": f.book_table,
        "rest_types": sorted(f.rest_types),
        "listing_types": sorted(f.listing_types),
    }


def keyword_record(k: KeywordFilters) -> dict:
    return {
        "online_order": k.online_order,
        "book_table": k.book_table,
        "rest_types": sorted(k.rest_types),
        "listing_types": sorted(k.listing_types),
    }


def build_record(case: dict, run: int, prefs: UserPreferences, response, trace: Trace,
                 settings: Settings) -> dict:  # fmt: skip
    retrieval = trace.retrieval
    llm = trace.llm_result
    return {
        "case_id": case["id"],
        "run": run,
        "split": case.get("split", "dev"),
        "tags": case.get("tags", []),
        "prefs": prefs.model_dump(mode="json"),
        "top_k": prefs.top_k,
        "candidates": [candidate_record(row) for _, row in retrieval.candidates.iterrows()],
        "filters": filters_record(retrieval.filters),
        "exact_filters": filters_record(retrieval.exact_filters),
        "keyword_filters": keyword_record(retrieval.keyword_filters),
        "llm_called": trace.llm_called,
        "llm_error": trace.llm_error,
        "raw": llm.recommendation.model_dump() if llm else None,
        "response": response.model_dump(mode="json"),
        "usage": {
            "model": llm.model,
            "input_tokens": llm.input_tokens,
            "output_tokens": llm.output_tokens,
            "latency_s": round(llm.latency_s, 2),
            "fallback_used": llm.fallback_used,
            "request_id": llm.request_id,
        }
        if llm
        else None,
        "latency_s": round(trace.latency_s, 2),
        "budget_thresholds": [settings.budget_low_max, settings.budget_medium_max],
    }


def run_case(service: RecommendationService, case: dict, run: int) -> dict:
    """One case, one run, with the response cache off (eval.md §5.2 step 3)."""
    prefs = UserPreferences(**case["prefs"])
    response, trace = service.recommend_traced(prefs, use_cache=False)
    return build_record(case, run, prefs, response, trace, service.settings)


# --- Planning and cost ---------------------------------------------------------------------


def prices_for(model: str, override: str | None = None) -> tuple[float, float] | None:
    """Price per million (input, output) tokens: --prices, else the built-in table."""
    if override:
        inp, out = (float(x) for x in override.split(","))
        return inp, out
    return PRICES.get(model)


def plan(cases: list[dict], service: RecommendationService, runs: int, judge: bool,
         prices: str | None = None) -> dict:  # fmt: skip
    """Calls and estimated cost, without calling the LLM."""
    rows, llm_calls, tokens_in = [], 0, 0
    for case in cases:
        prefs = UserPreferences(**case["prefs"])
        result = service.retriever.find(prefs)
        calls = 0 if result.empty else runs
        payload_tokens = 0
        if not result.empty:
            payload = build_payload(prefs, result.candidates, result.relaxations, service.settings)
            payload_tokens = round((len(SYSTEM_PROMPT) + len(payload)) / CHARS_PER_TOKEN)
        llm_calls += calls
        tokens_in += payload_tokens * calls
        kinds = checks.relaxation_kinds(
            {
                "exact_filters": filters_record(result.exact_filters),
                "filters": filters_record(result.filters),
            }  # fmt: skip
        )
        rows.append({"id": case["id"], "candidates": len(result.candidates),
                     "relaxed": kinds, "est_input_tokens": payload_tokens})  # fmt: skip
    model = service.settings.llm_model
    price = prices_for(model, prices)
    judge_calls = llm_calls if judge else 0
    cost = None
    if price:
        main = tokens_in * price[0] + llm_calls * EST_OUTPUT_TOKENS * price[1]
        judged = (tokens_in + judge_calls * EST_JUDGE_EXTRA_INPUT) * price[0] if judge else 0
        judged += judge_calls * EST_JUDGE_OUTPUT_TOKENS * price[1]
        cost = round((main + judged) / 1e6, 2)
    return {"cases": rows, "llm_calls": llm_calls, "judge_calls": judge_calls,
            "est_cost_usd": cost, "model": model}  # fmt: skip


def print_plan(p: dict, runs: int) -> None:
    print(f"{'case':32} {'cands':>5}  {'relaxed':18} {'~input tok':>10}")
    for row in p["cases"]:
        relaxed = ",".join(row["relaxed"]) or "-"
        print(f"{row['id']:32} {row['candidates']:>5}  {relaxed:18} {row['est_input_tokens']:>10}")
    cost = f"${p['est_cost_usd']:.2f}" if p["est_cost_usd"] is not None else "unknown"
    if p["est_cost_usd"] is None:
        cost += " (pass --prices IN,OUT in $ per million tokens)"
    print(
        f"\n{len(p['cases'])} cases x {runs} runs: {p['llm_calls']} recommendation calls, "
        f"{p['judge_calls']} judge calls, model {p['model']}. Estimated cost: {cost}"
    )


# --- Reporting -----------------------------------------------------------------------------


def write_review_sheet(path: Path, results: list[dict], seed: int = 0) -> None:
    """Outputs to review by hand: all failures plus a random sample (eval.md §4.3)."""
    failed = [r for r in results if r["failures"]]
    rest = [r for r in results if not r["failures"] and r["response"]["recommendations"]]
    random.Random(seed).shuffle(rest)
    picked = failed + rest[: max(0, REVIEW_SAMPLE - len(failed))]
    lines = [f"# Hand review: {path.stem}", "",
             "Score each on Q2 (ranking, 1–5) and Q3 (helpfulness, 1–5); note tone, phrasing",
             "or anything the metrics missed. Copy the scores into `human_review` in the",
             "results JSON.", ""]  # fmt: skip
    for r in picked:
        prefs = r["prefs"]
        lines += [f"## {r['case_id']} (run {r['run']})", "",
                  f"**Preferences:** `{json.dumps(prefs, ensure_ascii=False)}`", ""]  # fmt: skip
        if r["failures"]:
            lines += ["**Automatic failures:**", *[f"- {f}" for f in r["failures"]], ""]
        if r["response"]["relaxations"]:
            lines += ["**Relaxations:** " + " ".join(r["response"]["relaxations"]), ""]
        if r["response"]["summary"]:
            lines += [f"**Summary:** {r['response']['summary']}", ""]
        for rec in r["response"]["recommendations"]:
            rating = rec["rating"] if rec["rating"] is not None else "unrated"
            label = "AI" if rec["ai_generated"] else "template"
            lines.append(f"{rec['rank']}. **{rec['name']}** ({rating}, {rec['votes']} votes, "
                         f"₹{rec['cost_for_two']}) [{label}]: {rec['explanation']}")  # fmt: skip
        lines += ["", "Q2: _ / 5 · Q3: _ / 5 · Notes: ", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def print_summary(summary: dict, results: list[dict]) -> None:
    failed = [r for r in results if r["failures"]]
    if failed:
        print("\nFAILURES")
        for r in failed:
            for f in r["failures"]:
                print(f"  {r['case_id']} #{r['run']}: {f}")
    soft = [(r, n) for r in results for n in r["soft"]]
    if soft:
        print("\nNOTES (report only)")
        for r, note in soft:
            print(f"  {r['case_id']} #{r['run']}: {note}")
    print("\nSUMMARY")
    for key, value in summary.items():
        if key != "gate":
            print(f"  {key:32} {value}")
    print("\nRELEASE GATE")
    for key, ok in summary["gate"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {key}")
    print(f"\n{'PASSED' if summary['passed'] else 'FAILED'}")


# --- Main ----------------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    p.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    p.add_argument("--tags", help="only cases with any of these comma-separated tags")
    p.add_argument("--runs", type=int, default=3, help="runs per case (default 3)")
    p.add_argument("--effort", help="override LLM_EFFORT")
    p.add_argument("--max-candidates", type=int, help="override MAX_CANDIDATES")
    p.add_argument("--model", help="override LLM_MODEL")
    p.add_argument("--judge-model", help="judge model (default EVAL_JUDGE_MODEL, else LLM_MODEL)")
    p.add_argument("--prices", help="$ per million input,output tokens for cost figures, "
                   "e.g. 2.5,10 (built in for claude-opus-5-5)")  # fmt: skip
    p.add_argument("--no-judge", action="store_true", help="skip Q1-Q4 (cheaper)")
    p.add_argument("--workers", type=int, default=4, help="parallel case runs (default 4)")
    p.add_argument("--dry-run", action="store_true", help="print the plan and cost, then exit")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.add_argument(
        "--allow-fallback",
        action="store_true",
        help="keep going when the LLM is unavailable (tests the harness only)",
    )
    p.add_argument("--out", type=Path, default=RESULTS_DIR)
    return p.parse_args(argv)


def make_settings(args: argparse.Namespace) -> Settings:
    # The eval measures LLM quality, so the API's spend cap must not swap in fallbacks;
    # its cost is shown and confirmed up front instead.
    overrides: dict = {"llm_call_limit": 0}
    if args.effort:
        overrides["llm_effort"] = args.effort
    if args.max_candidates:
        overrides["max_candidates"] = args.max_candidates
    if args.model:
        overrides["llm_model"] = args.model
    return Settings(**overrides)


def main(argv: list[str] | None = None, service: RecommendationService | None = None,
         judge=None) -> int:  # fmt: skip
    args = parse_args(argv)
    settings = service.settings if service else make_settings(args)
    if service is None:
        repo = RestaurantRepository.load(settings=settings)
        service = RecommendationService(repo, create_llm_client(settings), settings)
    use_judge = not args.no_judge

    cases = load_cases(args.cases, args.split, args.tags.split(",") if args.tags else None)
    if not cases:
        print("No cases selected.")
        return 2
    errors = validate_cases(cases, service.repository)
    if errors:
        print("Invalid cases:\n  " + "\n  ".join(errors))
        return 2

    the_plan = plan(cases, service, args.runs, use_judge, args.prices)
    print_plan(the_plan, args.runs)
    if args.dry_run:
        return 0
    if not args.yes:
        if not sys.stdin.isatty():
            print("Not starting without confirmation; pass --yes to run non-interactively.")
            return 2
        if input("Start the run? [y/N] ").strip().lower() not in {"y", "yes"}:
            return 2

    if use_judge and judge is None:
        from tests.eval.judge import DEFAULT_JUDGE_MODEL, Judge

        judge = Judge(settings, args.judge_model or DEFAULT_JUDGE_MODEL)
        print(f"Judge: {judge.provider} / {judge.model}")

    jobs = [(case, run) for case in cases for run in range(1, args.runs + 1)]

    def execute(job: tuple[dict, int]) -> dict:
        case, run = job
        record = run_case(service, case, run)
        result = {**record, **checks.evaluate(record, case, SYSTEM_PROMPT)}
        if judge is not None and record["usage"] and record["response"]["recommendations"]:
            try:
                result["judge"] = judge.grade(record)
            except Exception as exc:  # recorded, not fatal: the hard metrics still count
                result["judge_error"] = f"{type(exc).__name__}: {exc}"
        return result

    # Run one job first: if the LLM isn't usable, stop before spending anything else
    first = execute(jobs[0])
    if first["llm_error"] in MISCONFIGURED_REASONS and not args.allow_fallback:
        print(f"\nThe LLM is unavailable ({first['llm_error']}). Set up credentials "
              "(`ant auth login` or ANTHROPIC_API_KEY), or pass --allow-fallback to test "
              "the harness on fallback output.")  # fmt: skip
        return 2
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        rest = list(pool.map(execute, jobs[1:]))
    results = sorted([first, *rest], key=lambda r: ([c["id"] for c in cases].index(r["case_id"]),
                                                    r["run"]))  # fmt: skip

    prices = prices_for(settings.llm_model, args.prices) or (0.0, 0.0)
    judged = judge is not None
    summary = checks.summarize(results, prices, judged)
    run_id = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S")
    name = f"{run_id}_prompt-{PROMPT_VERSION}_{settings.llm_effort}"
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "run_id": run_id,
        "config": {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "effort": settings.llm_effort,
            "max_candidates": settings.max_candidates,
            "prompt_version": PROMPT_VERSION,
            "judge_model": getattr(judge, "model", None),
            "judge_prompt_version": _judge_version() if judged else None,
            "dataset_version": service.repository.dataset_version,
            "runs_per_case": args.runs,
            "split": args.split,
            "tags": args.tags,
            "cases": [c["id"] for c in cases],
        },
        "summary": summary,
        "consistency": checks.consistency(results)["C1_per_case"],
        "cases": results,
        "human_review": [],
    }
    out = args.out / f"{name}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_review_sheet(args.out / f"{name}_review.md", results)
    print_summary(summary, results)
    print(f"\nResults: {out}\nReview sheet: {out.with_name(name + '_review.md')}")
    return 0 if summary["passed"] else 1


def _judge_version() -> str:
    from tests.eval.judge import JUDGE_PROMPT_VERSION

    return JUDGE_PROMPT_VERSION


if __name__ == "__main__":
    raise SystemExit(main())
