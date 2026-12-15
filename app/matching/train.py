"""Train on train candidates and select a direct-pair threshold on dev candidates."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import brier_score_loss

from app.matching.blocking import generate_candidates
from app.matching.features import feature_rows
from app.matching.model import (
    calibrate_pair_model,
    choose_threshold,
    fit_pair_model,
    save_pair_model,
)
from app.matching.normalize import normalize_record
from app.matching.rules import rule_scores

ROOT = Path(__file__).resolve().parents[2]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _load_split(name: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    records = _read_csv(ROOT / "data" / "splits" / f"{name}_records.csv")
    truth_rows = _read_csv(ROOT / "data" / "ground_truth" / f"{name}_truth.csv")
    entity_by_record = {row["record_id"]: row["entity_id"] for row in truth_rows}
    normalized: list[dict[str, Any]] = []
    for row in records:
        normalized.append(
            {
                **row,
                **normalize_record(row),
                "record_id": row["record_id"],
                "source_system": row["source_system"],
            }
        )
    return normalized, entity_by_record


def _labels_for_pairs(
    records: list[dict[str, Any]], entity_by_record: dict[str, str], pairs: tuple[tuple[int, int], ...]
) -> list[int]:
    return [
        int(entity_by_record[records[left]["record_id"]] == entity_by_record[records[right]["record_id"]])
        for left, right in pairs
    ]


def _direct_pair_metrics(
    labels: list[int], predicted: list[bool], total_true_pairs: int
) -> dict[str, float | int]:
    true_positive = sum(int(label == 1 and pred) for label, pred in zip(labels, predicted))
    false_positive = sum(int(label == 0 and pred) for label, pred in zip(labels, predicted))
    false_negative = total_true_pairs - true_positive
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / total_true_pairs if total_true_pairs else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive_pairs": true_positive,
        "false_positive_pairs": false_positive,
        "false_negative_pairs_including_blocking": false_negative,
    }


def _total_true_pairs(records: list[dict[str, Any]], entity_by_record: dict[str, str]) -> int:
    sizes: dict[str, int] = {}
    for row in records:
        entity = entity_by_record[row["record_id"]]
        sizes[entity] = sizes.get(entity, 0) + 1
    return sum(size * (size - 1) // 2 for size in sizes.values())


def _run_records(
    records: list[dict[str, Any]], truth: dict[str, str]
) -> tuple[list[dict[str, float]], tuple[tuple[int, int], ...], list[int], dict[str, Any]]:
    blocking = generate_candidates(records)
    rows = feature_rows(records, blocking.pairs)
    labels = _labels_for_pairs(records, truth, blocking.pairs)
    total_true_pairs = _total_true_pairs(records, truth)
    metrics = {
        "records": len(records),
        "candidate_pairs": len(blocking.pairs),
        "candidate_recall": (
            sum(labels) / total_true_pairs if total_true_pairs else 0.0
        ),
        "total_true_pairs": total_true_pairs,
        "blocking_by_rule": blocking.per_rule,
        "oversized_blocks": blocking.oversized_blocks,
    }
    return rows, blocking.pairs, labels, {"records": records, "metrics": metrics, "truth": truth}


def _run_split(name: str) -> tuple[list[dict[str, float]], tuple[tuple[int, int], ...], list[int], dict[str, Any]]:
    records, truth = _load_split(name)
    return _run_records(records, truth)


def _internal_train_calibration_split(
    seed: int = 4201,
) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]], dict[str, str]]:
    records, truth = _load_split("train")
    entities = list(set(truth.values()))
    random.Random(seed).shuffle(entities)
    calibration_entities = set(entities[: max(2, len(entities) // 10)])
    fit_records = [row for row in records if truth[row["record_id"]] not in calibration_entities]
    calibration_records = [row for row in records if truth[row["record_id"]] in calibration_entities]
    fit_truth = {row["record_id"]: truth[row["record_id"]] for row in fit_records}
    calibration_truth = {
        row["record_id"]: truth[row["record_id"]] for row in calibration_records
    }
    return fit_records, fit_truth, calibration_records, calibration_truth


def _calibration_metrics(labels: list[int], probabilities: np.ndarray, bins: int = 10) -> dict[str, Any]:
    if not labels:
        return {"brier_score": None, "expected_calibration_error": None, "reliability_bins": []}
    targets = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=float)
    reliability: list[dict[str, float | int]] = []
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, bins):
        upper = lower + 0.1
        mask = (probabilities >= lower) & (probabilities < upper if upper < 1.0 else probabilities <= 1.0)
        if not mask.any():
            continue
        confidence = float(probabilities[mask].mean())
        observed = float(targets[mask].mean())
        weight = float(mask.mean())
        ece += weight * abs(confidence - observed)
        reliability.append(
            {"lower": float(lower), "upper": float(upper), "count": int(mask.sum()), "mean_score": confidence, "match_rate": observed}
        )
    return {
        "brier_score": float(brier_score_loss(targets, probabilities)),
        "expected_calibration_error": ece,
        "reliability_bins": reliability,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()

    fit_records, fit_truth, calibration_records, calibration_truth = _internal_train_calibration_split()
    train_rows, _, train_labels, fit_data = _run_records(fit_records, fit_truth)
    calibration_rows, _, calibration_labels, calibration_data = _run_records(
        calibration_records, calibration_truth
    )
    dev_rows, dev_pairs, dev_labels, dev_data = _run_split("dev")
    model = fit_pair_model(train_rows, train_labels)
    raw_calibration_probabilities = model.raw_predict_proba(calibration_rows)
    calibration_before = _calibration_metrics(calibration_labels, raw_calibration_probabilities)
    calibrate_pair_model(model, calibration_rows, calibration_labels)
    calibration_probabilities = model.predict_proba(calibration_rows)
    calibration_after = _calibration_metrics(calibration_labels, calibration_probabilities)
    use_calibrator = (
        calibration_after["brier_score"] <= calibration_before["brier_score"]
        and calibration_after["expected_calibration_error"]
        <= calibration_before["expected_calibration_error"]
    )
    if not use_calibrator:
        model.calibrator = None
    calibration_selected = "platt" if use_calibrator else "raw_model_score"
    probabilities = model.predict_proba(dev_rows)
    total_true = int(dev_data["metrics"]["total_true_pairs"])
    threshold, threshold_metrics = choose_threshold(dev_labels, probabilities, total_true)
    model.threshold = threshold
    dev_predicted = probabilities >= threshold
    end_to_end_metrics = _direct_pair_metrics(dev_labels, dev_predicted.tolist(), total_true)
    baseline_scores = np.asarray(rule_scores(dev_data["records"], dev_pairs), dtype=float)
    baseline_threshold, baseline_threshold_metrics = choose_threshold(
        dev_labels, baseline_scores, total_true
    )
    baseline_metrics = _direct_pair_metrics(
        dev_labels, (baseline_scores >= baseline_threshold).tolist(), total_true
    )

    metrics = {
        "train": fit_data["metrics"],
        "calibration": {
            **calibration_data["metrics"],
            "before": calibration_before,
            "after": calibration_after,
            "selected": calibration_selected,
        },
        "development": {
            **dev_data["metrics"],
            "rules_baseline": {
                "selected_threshold": baseline_threshold,
                "direct_pair_metrics_including_blocking_misses": baseline_metrics,
                "threshold_selection_metrics": baseline_threshold_metrics,
            },
            "classifier_threshold_selection_metrics": threshold_metrics,
            "direct_pair_metrics_including_blocking_misses": end_to_end_metrics,
            "selected_threshold": threshold,
        },
        "note": (
            "Direct pair-link metrics are not final entity-cluster pairwise F1. "
            "Stage 5 adds guarded grouping and cluster-level evaluation."
        ),
    }
    save_pair_model(model, args.models, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
