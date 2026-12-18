"""Manual end-to-end check: retriever -> prompt -> real LLM, for 3 sample queries.

    python scripts/try_llm.py            # calls the real API (costs a few cents per query)
    python scripts/try_llm.py --dry-run  # builds the prompts only; no API call

Uses LLM_PROVIDER from .env. Needs credentials: for Anthropic, `ant auth login` or
ANTHROPIC_API_KEY; for other providers, LLM_API_KEY (see .env.example).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from recommender.config import get_settings
from recommender.data.repository import RestaurantRepository
from recommender.formatting import format_inr
from recommender.llm.base import LLMUnavailable
from recommender.llm.factory import create_llm_client
from recommender.llm.prompt import PROMPT_VERSION, build_payload
from recommender.models import UserPreferences
from recommender.retrieval import CandidateRetriever

SAMPLES = [
    UserPreferences(location="Indiranagar", budget="medium", cuisines=["Italian"], min_rating=4.0),
    UserPreferences(
        location="Koramangala 5th Block",
        budget="low",
        min_rating=4.0,
        additional_preferences="family-friendly, quick service",
    ),
    UserPreferences(
        location="Jayanagar", budget="low", cuisines=["South Indian"], min_rating=4.0, top_k=3
    ),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="build prompts, don't call the API")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("recommender").setLevel(logging.INFO)

    settings = get_settings()
    repo = RestaurantRepository.load(settings=settings)
    retriever = CandidateRetriever(repo, settings)
    client = None if args.dry_run else create_llm_client(settings)
    print(f"model={settings.llm_model} effort={settings.llm_effort} prompt={PROMPT_VERSION}")

    failures = 0
    for prefs in SAMPLES:
        result = retriever.find(prefs)
        payload = build_payload(prefs, result.candidates, result.relaxations, settings)
        print("\n" + "=" * 80)
        print(json.dumps(prefs.model_dump(mode="json", exclude_defaults=True), ensure_ascii=False))
        print(f"{len(result.candidates)} candidates; payload {len(payload):,} chars "
              f"(~{len(payload) // 4:,} tokens)")  # fmt: skip
        for message in result.relaxations:
            print(f"  relaxed: {message}")
        if args.dry_run or result.empty:
            continue

        try:
            llm = client.rank(payload)
        except LLMUnavailable as exc:
            print(f"  LLM unavailable ({exc.reason}): {exc.detail[:200]}")
            failures += 1
            continue

        known = dict(zip(result.candidates["restaurant_id"], result.candidates.index, strict=True))
        bad = [p.restaurant_id for p in llm.recommendation.picks if p.restaurant_id not in known]
        print(f"  model={llm.model} in={llm.input_tokens:,} out={llm.output_tokens:,} "
              f"latency={llm.latency_s}s fallback={llm.fallback_used}")  # fmt: skip
        print(f"  picks: {len(llm.recommendation.picks)}; unknown ids: {bad or 'none'}")
        failures += bool(bad)
        for pick in sorted(llm.recommendation.picks, key=lambda p: p.rank):
            if pick.restaurant_id not in known:
                continue
            row = result.candidates.loc[known[pick.restaurant_id]]
            cost = format_inr(row["cost_for_two"]) if row["cost_for_two"] is not None else "?"
            print(f"\n  #{pick.rank} {row['name']}  ★{row['rating']}  {cost} for two  "
                  f"{', '.join(row['cuisines'])}")  # fmt: skip
            print(f"     {pick.explanation}")
        print(f"\n  Summary: {llm.recommendation.summary}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
