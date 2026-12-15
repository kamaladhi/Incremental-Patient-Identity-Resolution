"""Train on train candidates and select thresholds via entity-disjoint OOF CV."""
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


def _entity_oof_cv(
    records: list[dict[str, Any]],
    truth: dict[str, str],
    folds: int = 5,
    seed: int = 4202,
) -> dict[str, Any]:
    entities = sorted(set(truth.values()))
    random.Random(seed).shuffle(entities)
    fold_by_entity = {entity_id: index % folds for index, entity_id in enumerate(entities)}

    oof_labels: list[int] = []
    oof_raw_probs: list[float] = []
    oof_rule_scores: list[float] = []
    oof_total_true = 0
    fold_summaries: list[dict[str, float | int]] = []

    for fold in range(folds):
        val_records = [row for row in records if fold_by_entity[truth[row["record_id"]]] == fold]
        train_records = [row for row in records if fold_by_entity[truth[row["record_id"]]] != fold]
        val_truth = {row["record_id"]: truth[row["record_id"]] for row in val_records}
        train_truth = {row["record_id"]: truth[row["record_id"]] for row in train_records}

        tr_rows, _, tr_labels, _ = _run_records(train_records, train_truth)
        va_rows, va_pairs, va_labels, va_data = _run_records(val_records, val_truth)
        fold_model = fit_pair_model(tr_rows, tr_labels)
        fold_probs = fold_model.raw_predict_proba(va_rows)
        fold_true = int(va_data["metrics"]["total_true_pairs"])
        fold_metrics = _direct_pair_metrics(va_labels, (fold_probs >= 0.5).tolist(), fold_true)
        fold_summaries.append(
            {
                "fold": fold,
                "records": len(val_records),
                "candidate_pairs": len(va_pairs),
                "candidate_recall": float(va_data["metrics"]["candidate_recall"]),
                "f1_at_0_5": float(fold_metrics["f1"]),
                "precision_at_0_5": float(fold_metrics["precision"]),
                "recall_at_0_5": float(fold_metrics["recall"]),
            }
        )
        oof_labels.extend(va_labels)
        oof_raw_probs.extend(fold_probs.tolist())
        oof_rule_scores.extend(rule_scores(va_data["records"], va_pairs))
        oof_total_true += fold_true

    return {
        "folds": folds,
        "fold_summaries": fold_summaries,
        "f1_at_0_5_mean": float(np.mean([item["f1_at_0_5"] for item in fold_summaries])),
        "f1_at_0_5_std": float(np.std([item["f1_at_0_5"] for item in fold_summaries])),
        "oof_labels": oof_labels,
        "oof_raw_probs": np.asarray(oof_raw_probs, dtype=float),
        "oof_rule_scores": np.asarray(oof_rule_scores, dtype=float),
        "oof_total_true": oof_total_true,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()

    fit_records, fit_truth, calibration_records, calibration_truth = _internal_train_calibration_split()
    train_rows, _, train_labels, fit_data = _run_records(fit_records, fit_truth)
    calibration_rows, _, calibration_labels, calibration_data = _run_records(
        calibration_records, calibration_truth
    )
    dev_rows, dev_pairs, dev_labels, dev_data = _run_split("dev")

    cv_result = _entity_oof_cv(fit_records, fit_truth, folds=args.cv_folds)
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

    oof_probs = (
        model.calibrator.predict_proba(cv_result["oof_raw_probs"].reshape(-1, 1))[:, 1]
        if model.calibrator is not None
        else cv_result["oof_raw_probs"]
    )
    threshold, threshold_metrics = choose_threshold(
        cv_result["oof_labels"], oof_probs, int(cv_result["oof_total_true"])
    )
    model.threshold = threshold

    baseline_threshold, baseline_oof_metrics = choose_threshold(
        cv_result["oof_labels"], cv_result["oof_rule_scores"], int(cv_result["oof_total_true"])
    )

    probabilities = model.predict_proba(dev_rows)
    total_true = int(dev_data["metrics"]["total_true_pairs"])
    dev_predicted = probabilities >= threshold
    end_to_end_metrics = _direct_pair_metrics(dev_labels, dev_predicted.tolist(), total_true)
    baseline_scores = np.asarray(rule_scores(dev_data["records"], dev_pairs), dtype=float)
    baseline_metrics = _direct_pair_metrics(
        dev_labels, (baseline_scores >= baseline_threshold).tolist(), total_true
    )

    metrics = {
        "train": fit_data["metrics"],
        "entity_cv": {
            "folds": cv_result["folds"],
            "f1_at_0_5_mean": cv_result["f1_at_0_5_mean"],
            "f1_at_0_5_std": cv_result["f1_at_0_5_std"],
            "oof_total_true_pairs": cv_result["oof_total_true"],
            "oof_threshold_selection_metrics": threshold_metrics,
            "oof_rules_threshold_selection_metrics": baseline_oof_metrics,
            "fold_summaries": cv_result["fold_summaries"],
        },
        "calibration": {
            **calibration_data["metrics"],
            "before": calibration_before,
            "after": calibration_after,
            "selected": calibration_selected,
        },
        "development": {
            **dev_data["metrics"],
            "rules_baseline": {
                "selected_threshold_from_oof": baseline_threshold,
                "direct_pair_metrics_including_blocking_misses": baseline_metrics,
            },
            "classifier_oof_threshold_metrics": threshold_metrics,
            "direct_pair_metrics_including_blocking_misses": end_to_end_metrics,
            "selected_threshold_from_oof": threshold,
        },
        "note": (
            "Threshold was selected on entity-disjoint out-of-fold train predictions; "
            "development metrics are strictly out-of-sample. Final entity-cluster evaluation "
            "adds guarded grouping via eval.evaluate and eval.ablations."
        ),
    }
    save_pair_model(model, args.models, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
