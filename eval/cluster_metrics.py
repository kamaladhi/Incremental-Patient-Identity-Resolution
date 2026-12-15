"""Pairwise and B-cubed metrics for record-to-entity partitions."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Mapping


def cluster_metrics(
    truth_by_record: Mapping[str, str],
    predicted_by_record: Mapping[str, str],
) -> dict[str, float | int]:
    if set(truth_by_record) != set(predicted_by_record):
        raise ValueError("truth and predictions must cover exactly the same record IDs")
    if not truth_by_record:
        raise ValueError("cannot score an empty record set")

    true_counts = Counter(truth_by_record.values())
    predicted_counts = Counter(predicted_by_record.values())
    intersection_counts: Counter[tuple[str, str]] = Counter()
    true_to_predicted: dict[str, set[str]] = defaultdict(set)
    predicted_to_true: dict[str, set[str]] = defaultdict(set)

    for record_id, true_entity in truth_by_record.items():
        predicted_entity = predicted_by_record[record_id]
        intersection_counts[(true_entity, predicted_entity)] += 1
        true_to_predicted[true_entity].add(predicted_entity)
        predicted_to_true[predicted_entity].add(true_entity)

    true_pairs = sum(size * (size - 1) // 2 for size in true_counts.values())
    predicted_pairs = sum(size * (size - 1) // 2 for size in predicted_counts.values())
    true_positive_pairs = sum(
        size * (size - 1) // 2 for size in intersection_counts.values()
    )
    pairwise_precision = true_positive_pairs / predicted_pairs if predicted_pairs else 0.0
    pairwise_recall = true_positive_pairs / true_pairs if true_pairs else 0.0
    pairwise_f1 = (
        2 * pairwise_precision * pairwise_recall / (pairwise_precision + pairwise_recall)
        if pairwise_precision + pairwise_recall
        else 0.0
    )

    b3_precision = 0.0
    b3_recall = 0.0
    for record_id, true_entity in truth_by_record.items():
        predicted_entity = predicted_by_record[record_id]
        intersection = intersection_counts[(true_entity, predicted_entity)]
        b3_precision += intersection / predicted_counts[predicted_entity]
        b3_recall += intersection / true_counts[true_entity]
    count = len(truth_by_record)
    b3_precision /= count
    b3_recall /= count
    b3_f1 = (
        2 * b3_precision * b3_recall / (b3_precision + b3_recall)
        if b3_precision + b3_recall
        else 0.0
    )

    return {
        "pairwise_precision": pairwise_precision,
        "pairwise_recall": pairwise_recall,
        "pairwise_f1": pairwise_f1,
        "b3_precision": b3_precision,
        "b3_recall": b3_recall,
        "b3_f1": b3_f1,
        "true_positive_pairs": true_positive_pairs,
        "predicted_positive_pairs": predicted_pairs,
        "true_positive_pairs_total": true_pairs,
        "impure_predicted_clusters": sum(
            len(entities) > 1 for entities in predicted_to_true.values()
        ),
        "split_true_entities": sum(
            len(entities) > 1 for entities in true_to_predicted.values()
        ),
        "largest_predicted_cluster": max(predicted_counts.values()),
    }
