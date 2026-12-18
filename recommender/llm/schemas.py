"""The structured output the LLM must return (architecture.md §4.6).

Kept free of validation constraints (lengths, ranges) on purpose: the service checks
and repairs the output itself (Phase 4), so the model is never rejected for a detail.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class RankedPick(BaseModel):
    restaurant_id: str = Field(description="The candidate's id, copied exactly, e.g. 'r_8f3a1c2d'.")
    rank: int = Field(description="1 for the best fit, then 2, 3, ...")
    explanation: str = Field(
        description="2-3 sentences to the user on why this place fits, citing facts from the data."
    )
    preference_match: list[str] = Field(
        description="Which of the user's preferences this place satisfies, e.g. ['Italian']."
    )


class LLMRecommendation(BaseModel):
    picks: list[RankedPick]
    summary: str = Field(description="One short paragraph comparing the top choices.")
