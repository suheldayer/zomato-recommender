"""LLM judge for the quality metrics Q1–Q4 (eval.md §4.3).

The rubric lives in judge_prompt.md; bump JUDGE_PROMPT_VERSION whenever it changes, and
re-calibrate against hand grades (eval.md §4.3).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from recommender.config import Settings
from recommender.llm.factory import create_llm_client

JUDGE_PROMPT_VERSION = "j1"
JUDGE_PROMPT = (Path(__file__).parent / "judge_prompt.md").read_text(encoding="utf-8")
# Unset: the judge uses the app's LLM_MODEL (same provider either way)
DEFAULT_JUDGE_MODEL = os.environ.get("EVAL_JUDGE_MODEL") or None


class PickVerdict(BaseModel):
    restaurant_id: str
    addresses_preferences: bool = Field(description="Q1")
    q1_reason: str
    helpfulness: int = Field(description="Q3, an integer from 1 to 5")
    q3_reason: str


class JudgeVerdict(BaseModel):
    picks: list[PickVerdict]
    ranking: int = Field(description="Q2, an integer from 1 to 5")
    ranking_reason: str
    summary_quality: int | None = Field(description="Q4, 1 to 5, or null when no summary")
    summary_reason: str


def _clamp(score: int | None) -> int | None:
    return None if score is None else max(1, min(5, int(score)))


def judge_input(record: dict) -> str:
    """Compact JSON for the judge: preferences, candidates and what the user saw."""
    keep = ["restaurant_id", "name", "cuisines", "rating", "votes", "cost_for_two",
            "rest_types", "dish_liked", "review_snippets", "matched_exactly"]  # fmt: skip
    response = record["response"]
    data = {
        "preferences": record["prefs"],
        "relaxations": response["relaxations"],
        "candidates": [{k: c.get(k) for k in keep} for c in record["candidates"]],
        "response": {
            "recommendations": [
                {k: r[k] for k in ("rank", "restaurant_id", "name", "explanation")}
                for r in response["recommendations"]
            ],
            "summary": response["summary"],
        },
    }
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class Judge:
    """Grades with the configured LLM provider; the model can differ from the app's."""

    def __init__(self, settings: Settings, model: str | None = None, client=None):
        self.model = model or DEFAULT_JUDGE_MODEL or settings.llm_model
        self.provider = settings.llm_provider
        self._client = client or create_llm_client(
            settings.model_copy(update={"llm_model": self.model})
        )

    def grade(self, record: dict) -> dict:
        """The verdict as a dict, plus usage. Raises on LLM errors (the runner records them)."""
        result = self._client.parse(JUDGE_PROMPT, judge_input(record), JudgeVerdict)
        data = result.parsed.model_dump()
        data["ranking"] = _clamp(data["ranking"])
        data["summary_quality"] = _clamp(data["summary_quality"])
        for pick in data["picks"]:
            pick["helpfulness"] = _clamp(pick["helpfulness"])
        data["usage"] = {
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "latency_s": result.latency_s,
        }
        return data
