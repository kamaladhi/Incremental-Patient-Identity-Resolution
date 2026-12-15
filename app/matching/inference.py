"""Run the trained matcher on records without accessing any ground truth."""
from __future__ import annotations

from typing import Any

from app.matching.blocking import BlockingResult, generate_candidates
from app.matching.cluster import GroupingResult, group_candidates
from app.matching.features import feature_rows
from app.matching.model import PairModel
from app.matching.normalize import normalize_record


def match_records(
    raw_records: list[dict[str, Any]],
    model: PairModel,
    review_threshold: float | None = None,
) -> tuple[list[dict[str, Any]], BlockingResult, GroupingResult]:
    normalized = [
        {
            **record,
            **normalize_record(record),
            "record_id": record["record_id"],
            "source_system": record["source_system"],
        }
        for record in raw_records
    ]
    blocking = generate_candidates(normalized)
    features = feature_rows(normalized, blocking.pairs)
    probabilities = model.predict_proba(features).tolist()
    grouping = group_candidates(
        normalized,
        blocking.pairs,
        probabilities,
        auto_threshold=model.threshold,
        review_threshold=review_threshold,
    )
    return normalized, blocking, grouping
