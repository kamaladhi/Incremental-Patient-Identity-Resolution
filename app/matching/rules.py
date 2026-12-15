"""Transparent, deliberately conservative matching baseline."""
from __future__ import annotations

from typing import Any

from app.matching.features import pair_features


def rule_score(left: dict[str, Any], right: dict[str, Any]) -> float:
    features = pair_features(left, right)
    score = (
        0.38 * features["phone_exact"]
        + 0.42 * features["member_suffix_agree"]
        + 0.18 * features["dob_exact"]
        + 0.12 * features["family_exact"]
        + 0.12 * features["given_similarity"]
        + 0.08 * features["family_similarity"]
        + 0.06 * features["address_similarity"]
        - 0.22 * features["gender_conflict"]
        - 0.32 * features["member_suffix_conflict"]
    )
    # Agreement on a shared address or common name is never enough by itself.
    if features["address_similarity"] > 0.95 and features["phone_exact"] == 0:
        score -= 0.08
    return max(0.0, min(1.0, score))


def rule_scores(
    records: list[dict[str, Any]], pairs: tuple[tuple[int, int], ...]
) -> list[float]:
    return [rule_score(records[left], records[right]) for left, right in pairs]
