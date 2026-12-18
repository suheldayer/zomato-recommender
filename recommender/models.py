"""Request and response models shared by the service, API and UI."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from recommender.config import MAX_TOP_K

MAX_CUISINES = 10  # edge-case.md IN-15
MAX_ADDITIONAL_PREFERENCES_CHARS = 300  # edge-case.md IN-51


class Budget(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"


class UserPreferences(BaseModel):
    """What the user asked for.

    Location and cuisine values are checked against the dataset by the repository
    (see `RestaurantRepository.resolve_location` / `resolve_cuisines`), not here,
    because the valid values come from the processed data.
    """

    location: str = Field(min_length=1, description="Bangalore neighborhood, e.g. 'Indiranagar'")
    budget: Budget | None = None
    cuisines: list[str] = Field(default_factory=list, max_length=MAX_CUISINES)
    min_rating: float = Field(0, ge=0, le=5)
    additional_preferences: str = Field("", max_length=MAX_ADDITIONAL_PREFERENCES_CHARS)
    online_order: bool | None = None
    book_table: bool | None = None
    top_k: int = Field(5, ge=1, le=MAX_TOP_K)

    @field_validator("location")
    @classmethod
    def _strip_location(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("location must not be blank")
        return value

    @field_validator("cuisines")
    @classmethod
    def _clean_cuisines(cls, values: list[str]) -> list[str]:
        """Trim spaces and drop blanks and case-insensitive duplicates (IN-11, IN-13)."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for value in values:
            item = " ".join(value.split())
            if item and item.casefold() not in seen:
                seen.add(item.casefold())
                cleaned.append(item)
        return cleaned

    @field_validator("additional_preferences")
    @classmethod
    def _clean_extras(cls, value: str) -> str:
        """Collapse whitespace; text made only of punctuation counts as empty (IN-56)."""
        value = " ".join(value.split())
        return value if any(ch.isalnum() for ch in value) else ""


# --- Output models (architecture.md §4.7) -------------------------------------------------


class Recommendation(BaseModel):
    """One result card. Every field except `explanation` comes from the dataset (SVC-05)."""

    rank: int
    restaurant_id: str
    name: str
    cuisines: list[str]
    rating: float | None  # None: not rated yet (see is_new)
    is_new: bool
    votes: int
    cost_for_two: int | None  # ₹ for two; None when the dataset has no cost
    location: str
    rest_type: str | None
    url: str | None
    explanation: str  # written by the LLM, or a template when ai_generated is False
    ai_generated: bool
    preference_match: list[str] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    recommendations: list[Recommendation]
    summary: str | None  # AI summary; None when no AI picks are shown
    relaxations: list[str]  # plain-English filter loosening steps, shown as a banner
    message: str | None = None  # e.g. "Only 2 restaurants match these preferences."
    candidate_count: int  # candidates sent to (or considered for) the LLM
    model: str | None  # model that wrote the explanations; None for fallback results
    fallback_reason: str | None = None  # why the LLM wasn't used, e.g. "timeout"
    prompt_version: str | None = None
    cached: bool = False  # served from the response cache, with no new LLM call
