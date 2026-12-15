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
    feature_chunk_size: int = 50_000,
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
    probabilities: list[float] = []
    for start in range(0, len(blocking.pairs), feature_chunk_size):
        chunk_pairs = blocking.pairs[start : start + feature_chunk_size]
        chunk_features = feature_rows(normalized, chunk_pairs)
        probabilities.extend(model.predict_proba(chunk_features).tolist())
    grouping = group_candidates(
        normalized,
        blocking.pairs,
        probabilities,
        auto_threshold=model.threshold,
        review_threshold=review_threshold,
    )
    return normalized, blocking, grouping
