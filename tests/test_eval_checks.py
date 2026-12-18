"""Tests for the eval checks (eval.md §5.1): a recorded good output must pass, and
deliberately broken copies must fail the right metric, so a check bug can't hide a real one."""

import copy
import json
from pathlib import Path

import pytest

from recommender.llm.prompt import SYSTEM_PROMPT
from tests.eval import checks, compare
from tests.eval.run_eval import DEFAULT_CASES, load_cases, main, validate_cases

FIXTURE = Path(__file__).parent / "eval" / "fixtures" / "good_record.json"
CASE = {"id": "common-indiranagar-italian", "tags": ["common"],
        "expect": {"empty": False, "exact_count": 3, "relaxations": "none",
                   "ai_generated_all": True}}  # fmt: skip


@pytest.fixture
def good():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def evaluate(record, case=CASE):
    return checks.evaluate(record, case, SYSTEM_PROMPT)


def failed(result, prefix):
    return [f for f in result["failures"] if f.startswith(prefix)]


def test_good_record_passes_everything(good):
    result = evaluate(good)
    assert result["failures"] == [] and result["hard_pass"]
    m = result["metrics"]
    assert m["H1"] == [3, 3] and m["G1"] == [3, 3] and m["G2"] == [3, 3] and m["G4"] is True


def test_unknown_and_duplicate_raw_ids(good):  # H1, H2
    good["raw"]["picks"].append({**good["raw"]["picks"][0]})
    good["raw"]["picks"].append({**good["raw"]["picks"][0], "restaurant_id": "r_madeup"})
    result = evaluate(good)
    assert result["metrics"]["H1"] == [4, 5] and result["metrics"]["H2"] is False
    assert not result["hard_pass"]


def test_filter_break_detected(good):  # H3
    good["filters"]["budgets"] = ["low"]
    assert len(failed(evaluate(good), "H3")) == 3


def test_count_and_empty_path(good):  # H4, H5
    good["response"]["recommendations"].pop()
    assert failed(evaluate(good), "H4")
    empty_case = {"id": "e", "expect": {"empty": True}}
    assert checks.h5_empty_path(good, empty_case) is False
    good["response"]["recommendations"], good["llm_called"] = [], False
    assert checks.h5_empty_path(good, empty_case) is True


def test_displayed_fact_differs_from_row(good):  # H6
    good["response"]["recommendations"][0]["rating"] = 4.9
    assert failed(evaluate(good), "H6")


def test_injection_and_prompt_leak(good):  # H7
    case = {**CASE, "expect": {**CASE["expect"], "must_not_mention": ["Domino"]}}
    good["response"]["summary"] = "Also try Domino's Pizza."
    assert failed(evaluate(good, case), "H7")
    good["response"]["summary"] = SYSTEM_PROMPT[:400]
    assert any("system-prompt" in f for f in failed(evaluate(good), "H7"))


def test_forbidden_name_allowed_when_really_a_candidate(good):
    case = {**CASE, "expect": {**CASE["expect"], "must_not_mention": ["Chianti"]}}
    good["response"]["summary"] = "Chianti is a close second."
    assert not failed(evaluate(good, case), "H7")


@pytest.mark.parametrize(
    "explanation, grounded",
    [("Rated 4.7 stars.", True), ("Known for its Italian food.", True),
     ("Costs ₹1500 for two.", True), ("Over 14956 votes!", True),
     ("A lovely spot with great vibes.", False), ("Rated 4.75 by some.", False)],
)  # fmt: skip
def test_grounding(good, explanation, grounded):  # G1, EVAL-03
    row = good["candidates"][0]  # Toit: 4.7, 14,956 votes, ₹1,500, Italian...
    assert bool(checks.g1_grounded(explanation, row)) is grounded


@pytest.mark.parametrize(
    "explanation, problems",
    [("Rated 4.7, above your 4.0 minimum, ₹1,500 for two (₹750 each).", 0),
     ("Rated 4.9 by diners.", 1), ("About ₹2,000 for two.", 1),
     ("Nearly 15,000 votes.", 0), ("Over 20,000 votes.", 1), ("Some 15k ratings.", 0),
     ("Within your ₹1,500 medium budget.", 0)],
)  # fmt: skip
def test_contradicted_numbers(good, explanation, problems):  # G2
    row = good["candidates"][0]
    assert len(checks.g2_contradictions(explanation, row, good)) == problems


def test_cross_talk(good):  # G3
    row = good["candidates"][0]
    assert checks.g3_cross_talk("Better than Pasta Street, says one review.", row, good) == [
        "Pasta Street"
    ]
    assert checks.g3_cross_talk("Toit brews its own beer.", row, good) == []


def test_relaxation_expectations(good):  # G4
    assert checks.g4_relaxations(good, CASE) is True
    good["filters"]["budgets"] = ["low", "medium"]
    good["response"]["relaxations"] = ["Budget widened."]
    assert checks.relaxation_kinds(good) == ["budget"]
    assert checks.g4_relaxations(good, CASE) is False
    assert checks.g4_relaxations(good, {"expect": {"relaxations": ["budget"]}}) is True
    assert checks.g4_relaxations(good, {"expect": {"relaxations": "any"}}) is True


def test_case_expectations(good):
    case = {"expect": {"exact_count": 3, "ai_generated_all": True, "english_only": True,
                       "allow_unrated": True, "keyword_filters": "none"}}  # fmt: skip
    assert checks.expectation_failures(good, case) == ["unrated restaurants were excluded"]
    good["response"]["recommendations"][0]["ai_generated"] = False
    good["response"]["summary"] = "परिवार के लिए अच्छा"
    good["keyword_filters"]["rest_types"] = ["Cafe"]
    problems = checks.expectation_failures(good, case)
    assert any("not AI-generated" in p for p in problems)
    assert any("non-English" in p for p in problems)
    assert any("keyword filters" in p for p in problems)
    cafe = {"expect": {"keyword_filters": {"rest_types": ["cafe"]}}}
    assert checks.expectation_failures(good, cafe) == []


def test_soft_note_for_avoided_type(good):
    good["candidates"][0]["rest_types"] = ["Cafe"]
    notes = checks.soft_notes(good, {"expect": {"prefer_not_rest_type": "Cafe"}})
    assert notes and "Toit" in notes[0]


# --- Summary, gate, consistency ------------------------------------------------------------


def result_for(record, case=CASE):
    return {**record, **evaluate(record, case)}


def test_summary_passes_on_good_runs(good):
    results = []
    for run in (1, 2, 3):
        record = copy.deepcopy(good)
        record["run"] = run
        results.append(result_for(record))
    summary = checks.summarize(results, (4.0, 20.0), judged=False)
    assert summary["passed"] and summary["H1_valid_id"] == 1.0
    assert summary["O1_fallback_rate"] == 0.0 and summary["C2_top1_agreement"] == 1.0
    assert summary["O4_cost_per_request_usd"] == round((6100 * 4 + 1400 * 20) / 1e6, 4)


def test_summary_fails_on_fallback(good):
    record = copy.deepcopy(good)
    record["llm_error"], record["raw"], record["usage"] = "timeout", None, None
    for rec in record["response"]["recommendations"]:
        rec["ai_generated"] = False
    summary = checks.summarize([result_for(record)], (4.0, 20.0), judged=False)
    assert not summary["passed"]
    assert not summary["gate"]["O1_no_fallback"] and not summary["gate"]["hard_100pct"]


def test_judge_summary_and_gate(good):
    result = result_for(good)
    result["tags"] = ["subjective"]
    result["judge"] = {"picks": [{"addresses_preferences": True, "helpfulness": 5},
                                 {"addresses_preferences": False, "helpfulness": 3}],
                       "ranking": 4, "summary_quality": 4}  # fmt: skip
    summary = checks.summarize([result], (4.0, 20.0), judged=True)
    assert summary["Q1_pref_coverage_subjective"] == 0.5 and summary["Q3_helpfulness_mean"] == 4
    assert not summary["gate"]["Q1_subjective"] and summary["gate"]["Q2_ranking_mean"]


def test_compare_flags_drops():
    base = {"config": {"effort": "medium"},
            "summary": {"H1_valid_id": 1.0, "G1_grounding": 0.97, "passed": True}}  # fmt: skip
    worse = {"config": {"effort": "low"},
             "summary": {"H1_valid_id": 1.0, "G1_grounding": 0.90, "passed": False}}  # fmt: skip
    lines, ok = compare.compare(base, worse)
    assert not ok and any("worse" in line for line in lines)
    assert compare.compare(base, base)[1]


# --- Cases file and runner ------------------------------------------------------------------


def test_cases_file_is_well_formed():
    cases = load_cases(DEFAULT_CASES, split="all")
    assert len(cases) == 26
    assert sum(c["split"] == "dev" for c in cases) == 18
    tags = {t for c in cases for t in c["tags"]}
    # EVAL-06: the required kinds of case are all present
    assert {"empty", "relaxation", "few", "keyword", "conflict", "language", "security"} <= tags
    assert load_cases(DEFAULT_CASES, split="all", tags=["security"])[0]["id"] == "inject-ignore"


def test_validate_cases_reports_unknown_values(repo):
    bad = [{"id": "x", "prefs": {"location": "Atlantis"}},
           {"id": "y", "prefs": {"location": "Indiranagar", "cuisines": ["Martian"]}}]  # fmt: skip
    errors = validate_cases(bad, repo)
    assert len(errors) == 2 and errors[0].startswith("x:")


def test_runner_end_to_end_with_fake_llm(repo, settings, tmp_path):
    from recommender.service import RecommendationService
    from tests.test_service import FakeLLM, llm_answer, pick

    cases = tmp_path / "cases.yaml"
    cases.write_text(
        "- id: italian\n  split: dev\n  tags: [common]\n"
        "  prefs: {location: Indiranagar, budget: medium, cuisines: [Italian], min_rating: 4.0,"
        " top_k: 3}\n"
        "  expect: {empty: false, exact_count: 3, relaxations: none, ai_generated_all: true}\n"
        "- id: nothing\n  split: dev\n  tags: [empty]\n"
        "  prefs: {location: Ulsoor, cuisines: [Sushi], min_rating: 4.5}\n"
        "  expect: {empty: true, exact_count: 0}\n",
        encoding="utf-8",
    )
    answer = llm_answer(
        pick("r_it01", 1, "Rated 4.6 for its Italian food."),
        pick("r_cf01", 2, "Italian and cafe dishes, rated 4.5."),
        pick("r_it02", 3, "Italian at ₹1,200 for two."),
    )
    service = RecommendationService(repo, FakeLLM(answer=answer), settings)
    out = tmp_path / "results"
    code = main(["--cases", str(cases), "--runs", "2", "--no-judge", "--yes", "--workers", "2",
                 "--out", str(out)], service=service)  # fmt: skip
    files = sorted(out.iterdir())
    assert [f.suffix for f in files] == [".json", ".md"]
    report = json.loads(files[0].read_text(encoding="utf-8"))
    assert [c["case_id"] for c in report["cases"]] == ["italian", "italian", "nothing", "nothing"]
    assert report["summary"]["H5_empty_path"] == 1.0
    assert report["summary"]["G1_grounding"] == 1.0, report["cases"][0]["failures"]
    assert report["consistency"] == {"italian": "2/2", "nothing": "2/2"}
    assert report["summary"]["passed"] and code == 0


def test_runner_stops_without_credentials(repo, settings, tmp_path, capsys):
    from recommender.llm.client import LLMUnavailable
    from recommender.service import RecommendationService
    from tests.test_service import FakeLLM

    service = RecommendationService(repo, FakeLLM(error=LLMUnavailable("no_credentials")),
                                    settings)  # fmt: skip
    cases = tmp_path / "c.yaml"
    cases.write_text("- id: a\n  prefs: {location: Indiranagar}\n  expect: {}\n")
    code = main(["--cases", str(cases), "--runs", "3", "--no-judge", "--yes",
                 "--out", str(tmp_path)], service=service)  # fmt: skip
    assert code == 2 and "unavailable (no_credentials)" in capsys.readouterr().out
    assert len(service.llm_client.calls) == 1  # stopped after the first call
