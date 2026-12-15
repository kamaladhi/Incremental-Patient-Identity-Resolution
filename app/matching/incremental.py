"""Pure matching policy for a late batch against indexed existing candidates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.matching.blocking import generate_candidates
from app.matching.cluster import group_candidates
from app.matching.features import feature_rows, pair_features
from app.matching.model import PairModel
from app.matching.normalize import normalize_record


@dataclass
class LateBatchResult:
    assignments: list[dict[str, Any]]
    review_cases: list[dict[str, Any]]
    candidate_count: int


def assign_late_batch(
    raw_records: list[dict[str, Any]],
    existing_candidates: dict[int, list[dict[str, Any]]],
    model: PairModel,
    ambiguity_margin: float = 0.08,
    review_threshold: float | None = None,
) -> LateBatchResult:
    """Assign incoming records to known entities, provisional groups, or review.

    existing_candidates maps incoming-record index to indexed history rows. Each
    history row must include existing_entity_id and the normalized comparison fields.
    """
    if not raw_records:
        raise ValueError("late batch must contain at least one record")
    normalized = [
        {
            **record,
            **normalize_record(record),
            "record_id": record["record_id"],
            "source_system": record["source_system"],
        }
        for record in raw_records
    ]
    batch_blocking = generate_candidates(normalized)
    batch_features = feature_rows(normalized, batch_blocking.pairs)
    batch_probabilities = model.predict_proba(batch_features).tolist()
    batch_groups = group_candidates(
        normalized,
        batch_blocking.pairs,
        batch_probabilities,
        auto_threshold=model.threshold,
        review_threshold=review_threshold,
    )

    group_members: dict[str, list[int]] = {}
    for index, entity_id in enumerate(batch_groups.assignments):
        group_members.setdefault(entity_id, []).append(index)

    assignments: list[dict[str, Any] | None] = [None] * len(raw_records)
    review_cases = list(batch_groups.review_cases)
    existing_pair_count = 0

    for group_id, members in group_members.items():
        scores_by_entity: dict[str, tuple[float, dict[str, Any], dict[str, Any]]] = {}
        for incoming_index in members:
            incoming = normalized[incoming_index]
            for history_row in existing_candidates.get(incoming_index, []):
                existing_entity_id = str(history_row.get("existing_entity_id", ""))
                if not existing_entity_id:
                    continue
                feature = pair_features(incoming, history_row)
                probability = float(model.predict_proba([feature])[0])
                existing_pair_count += 1
                previous = scores_by_entity.get(existing_entity_id)
                if previous is None or probability > previous[0]:
                    scores_by_entity[existing_entity_id] = (
                        probability,
                        incoming,
                        history_row,
                    )

        ordered = sorted(scores_by_entity.items(), key=lambda item: (-item[1][0], item[0]))
        best = ordered[0] if ordered else None
        second = ordered[1] if len(ordered) > 1 else None
        effective_review_threshold = (
            model.threshold * 0.5 if review_threshold is None else review_threshold
        )
        ambiguous = bool(
            best
            and second
            and second[1][0] >= effective_review_threshold
            and best[1][0] - second[1][0] < ambiguity_margin
        )

        if best and best[1][0] >= model.threshold and not ambiguous:
            for index in members:
                assignments[index] = {
                    "record_id": raw_records[index]["record_id"],
                    "entity_id": best[0],
                    "status": "linked_existing",
                    "score": best[1][0],
                }
        elif best and (ambiguous or best[1][0] >= effective_review_threshold):
            left, right = best[1][1], best[1][2]
            review_cases.append(
                {
                    "record_a": left.get("record_id"),
                    "record_b": right.get("record_id"),
                    "score": best[1][0],
                    "reason_codes": ["AMBIGUOUS_EXISTING_ENTITY"] if ambiguous else ["LATE_BATCH_REVIEW"],
                    "queue_reason": "multiple_existing_entities" if ambiguous else "below_auto_threshold",
                }
            )
            provisional_id = f"provisional_{group_id}"
            for index in members:
                assignments[index] = {
                    "record_id": raw_records[index]["record_id"],
                    "entity_id": provisional_id,
                    "status": "review",
                    "score": best[1][0],
                }
        else:
            provisional_id = f"new_{group_id}"
            for index in members:
                assignments[index] = {
                    "record_id": raw_records[index]["record_id"],
                    "entity_id": provisional_id,
                    "status": "new_entity",
                    "score": 0.0,
                }

    return LateBatchResult(
        assignments=[value for value in assignments if value is not None],
        review_cases=review_cases,
        candidate_count=len(batch_blocking.pairs) + existing_pair_count,
    )

