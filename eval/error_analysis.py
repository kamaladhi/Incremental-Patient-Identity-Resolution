"""Write development-only error examples without using sealed-test labels."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from app.matching.features import pair_features, feature_rows
from app.matching.inference import match_records
from app.matching.model import load_pair_model
from eval.cluster_metrics import cluster_metrics


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_map(path: Path, key: str, value: str) -> dict[str, str]:
    return {row[key]: row[value] for row in _read_rows(path)}


def _ordered_pair(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))


def analyze_dev_errors(
    records_path: Path,
    predictions_path: Path,
    truth_path: Path,
    corruption_path: Path,
    cohorts_path: Path,
    model_path: Path,
    example_limit: int = 10,
) -> dict[str, Any]:
    if example_limit < 1 or example_limit > 100:
        raise ValueError("example_limit must be between 1 and 100")
    records = _read_rows(records_path)
    by_id = {row["record_id"]: row for row in records}
    predicted = _read_map(predictions_path, "record_id", "entity_id")
    truth = _read_map(truth_path, "record_id", "entity_id")
    if set(by_id) != set(predicted) or set(by_id) != set(truth):
        raise ValueError("records, predictions, and truth must contain exactly the same record IDs")

    entity_cohort = _read_map(cohorts_path, "entity_id", "cohort")
    corruption_by_record: dict[str, list[str]] = defaultdict(list)
    for row in _read_rows(corruption_path):
        corruption_by_record[row["record_id"]].append(
            f"{row['field']}:{row['corruption']}"
        )

    members_by_prediction: dict[str, list[str]] = defaultdict(list)
    members_by_truth: dict[str, list[str]] = defaultdict(list)
    for record_id in by_id:
        members_by_prediction[predicted[record_id]].append(record_id)
        members_by_truth[truth[record_id]].append(record_id)

    predicted_pairs = {
        _ordered_pair(left, right)
        for members in members_by_prediction.values()
        for left, right in combinations(sorted(members), 2)
    }
    true_pairs = {
        _ordered_pair(left, right)
        for members in members_by_truth.values()
        for left, right in combinations(sorted(members), 2)
    }
    false_merges = predicted_pairs - true_pairs
    missed_links = true_pairs - predicted_pairs

    model = load_pair_model(model_path)
    normalized, blocking, grouping = match_records(records, model)
    scores = model.predict_proba(feature_rows(normalized, blocking.pairs)).tolist()
    score_by_ids: dict[tuple[str, str], float] = {}
    feature_by_ids: dict[tuple[str, str], dict[str, float]] = {}
    for pair, score in zip(blocking.pairs, scores):
        ids = _ordered_pair(
            str(normalized[pair[0]]["record_id"]),
            str(normalized[pair[1]]["record_id"]),
        )
        score_by_ids[ids] = float(score)
        feature_by_ids[ids] = pair_features(normalized[pair[0]], normalized[pair[1]])

    accepted_pairs = {
        _ordered_pair(str(edge["record_a"]), str(edge["record_b"]))
        for edge in grouping.accepted_edges
    }
    accepted_detail = {
        _ordered_pair(str(edge["record_a"]), str(edge["record_b"])): edge
        for edge in grouping.accepted_edges
    }
    review_pairs = {
        _ordered_pair(str(edge["record_a"]), str(edge["record_b"]))
        for edge in grouping.review_cases
    }
    review_detail = {
        _ordered_pair(str(edge["record_a"]), str(edge["record_b"])): edge
        for edge in grouping.review_cases
    }
    error_source_pairs: Counter[str] = Counter()
    error_cohorts: Counter[str] = Counter()
    error_missing_buckets: Counter[str] = Counter()
    error_corruption_buckets: Counter[str] = Counter()
    core_fields = ("first_name", "last_name", "date_of_birth", "gender", "phone", "address", "member_number_partial")

    def _bucket(count: int) -> str:
        if count == 0:
            return "0"
        if count == 1:
            return "1"
        return "2+"

    for error_type, error_pairs in (
        ("false_merge", false_merges),
        ("missed_link", missed_links),
    ):
        for left_id, right_id in error_pairs:
            source_pair = "|".join(
                sorted((by_id[left_id]["source_system"], by_id[right_id]["source_system"]))
            )
            error_source_pairs[f"{error_type}:{source_pair}"] += 1
            cohort_l = entity_cohort.get(truth[left_id], "unknown")
            cohort_r = entity_cohort.get(truth[right_id], "unknown")
            cohort_key = cohort_l if cohort_l == cohort_r else "|".join(sorted((cohort_l, cohort_r)))
            error_cohorts[f"{error_type}:{cohort_key}"] += 1

            missing_count = sum(
                1
                for rec in (by_id[left_id], by_id[right_id])
                for field in core_fields
                if not str(rec.get(field) or "").strip()
            )
            error_missing_buckets[f"{error_type}:{_bucket(missing_count)}"] += 1

            corr_count = len(corruption_by_record.get(left_id, [])) + len(
                corruption_by_record.get(right_id, [])
            )
            error_corruption_buckets[f"{error_type}:{_bucket(corr_count)}"] += 1

    review_queue_breakdown = Counter(
        str(item.get("queue_reason", "unknown")) for item in grouping.review_cases
    )

    def example(pair: tuple[str, str]) -> dict[str, Any]:
        left_id, right_id = pair
        left, right = by_id[left_id], by_id[right_id]
        pair_features_for_error = feature_by_ids.get(pair, {})
        return {
            "record_a": {
                key: left.get(key)
                for key in (
                    "record_id", "source_system", "first_name", "last_name",
                    "date_of_birth", "gender", "phone", "address", "member_number_partial",
                )
            },
            "record_b": {
                key: right.get(key)
                for key in (
                    "record_id", "source_system", "first_name", "last_name",
                    "date_of_birth", "gender", "phone", "address", "member_number_partial",
                )
            },
            "cohort": (
                entity_cohort.get(truth[left_id])
                if truth[left_id] == truth[right_id]
                else "different_entities"
            ),
            "corruptions": {
                left_id: corruption_by_record.get(left_id, []),
                right_id: corruption_by_record.get(right_id, []),
            },
            "candidate_generated": pair in score_by_ids,
            "pair_score": score_by_ids.get(pair),
            "accepted_as_direct_edge": pair in accepted_pairs,
            "queued_for_review": pair in review_pairs,
            "decision_evidence": (
                review_detail.get(pair)
                or accepted_detail.get(pair)
                or {}
            ),
            "feature_snapshot": {
                key: pair_features_for_error.get(key)
                for key in (
                    "given_similarity", "family_similarity", "dob_exact",
                    "dob_day_month_swap", "gender_conflict", "phone_exact",
                    "address_similarity", "member_suffix_agree", "member_suffix_conflict",
                )
            },
            "diagnostic_hint": (
                "The pair was omitted by blocking; test a high-recall pass and measure its added candidate volume."
                if pair not in score_by_ids
                else "Inspect pair evidence and grouping guards; do not change thresholds from this example alone."
            ),
        }

    false_examples = sorted(
        false_merges,
        key=lambda pair: (score_by_ids.get(pair, -1.0), pair),
        reverse=True,
    )[:example_limit]
    missed_examples = sorted(
        missed_links,
        key=lambda pair: (score_by_ids.get(pair, -1.0), pair),
        reverse=True,
    )[:example_limit]

    return {
        "split": "dev",
        "records": len(records),
        "overall": cluster_metrics(truth, predicted),
        "counts": {
            "false_merge_pairs": len(false_merges),
            "missed_same_entity_pairs": len(missed_links),
            "candidate_pairs": len(blocking.pairs),
            "candidate_recall": 1.0 - (sum(pair not in score_by_ids for pair in true_pairs) / len(true_pairs))
            if true_pairs
            else 1.0,
            "missed_links_with_candidate": sum(pair in score_by_ids for pair in missed_links),
            "missed_links_queued_for_review": sum(pair in review_pairs for pair in missed_links),
            "total_review_queue_cases": len(grouping.review_cases),
        },
        "review_queue_breakdown": dict(sorted(review_queue_breakdown.items())),
        "error_counts_by_type_and_source_pair": dict(sorted(error_source_pairs.items())),
        "error_counts_by_type_and_cohort": dict(sorted(error_cohorts.items())),
        "error_counts_by_type_and_missing_fields": dict(sorted(error_missing_buckets.items())),
        "error_counts_by_type_and_corruption_count": dict(sorted(error_corruption_buckets.items())),
        "false_merge_examples": [example(pair) for pair in false_examples],
        "missed_link_examples": [example(pair) for pair in missed_examples],
        "note": "Examples use development labels for diagnosis only; they are not threshold-tuning instructions.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev",), default="dev")
    parser.add_argument("--records", type=Path, default=Path("data/splits/dev_records.csv"))
    parser.add_argument("--predictions", type=Path, default=Path("predictions/dev_predictions.csv"))
    parser.add_argument("--truth", type=Path, default=Path("data/ground_truth/dev_truth.csv"))
    parser.add_argument("--corruptions", type=Path, default=Path("data/ground_truth/dev_corruptions.csv"))
    parser.add_argument("--cohorts", type=Path, default=Path("data/ground_truth/dev_cohorts.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/pair_model.joblib"))
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("reports/dev_error_analysis.json"))
    args = parser.parse_args()
    report = analyze_dev_errors(
        args.records,
        args.predictions,
        args.truth,
        args.corruptions,
        args.cohorts,
        args.model,
        args.examples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"split": report["split"], "counts": report["counts"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
