"""Train and persist a candidate-pair classifier with development-only tuning."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_fscore_support


@dataclass
class PairModel:
    classifier: HistGradientBoostingClassifier
    feature_names: tuple[str, ...]
    calibrator: LogisticRegression | None = None
    threshold: float = 0.5
    version: str = "pair-hgb-v1"

    def predict_proba(self, rows: list[dict[str, float]]) -> np.ndarray:
        raw = self.raw_predict_proba(rows)
        if self.calibrator is None:
            return raw
        return self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1]

    def raw_predict_proba(self, rows: list[dict[str, float]]) -> np.ndarray:
        if not rows:
            return np.empty(0, dtype=float)
        matrix = np.asarray([[row[name] for name in self.feature_names] for row in rows], dtype=float)
        return self.classifier.predict_proba(matrix)[:, 1]

    def predict(self, rows: list[dict[str, float]]) -> np.ndarray:
        return self.predict_proba(rows) >= self.threshold


def fit_pair_model(
    rows: list[dict[str, float]],
    labels: list[int],
    feature_names: tuple[str, ...] | None = None,
) -> PairModel:
    if len(rows) != len(labels):
        raise ValueError("feature rows and labels must have equal lengths")
    if not rows:
        raise ValueError("at least one candidate pair is required")
    if len(set(labels)) < 2:
        raise ValueError("training candidates must include both matches and non-matches")

    names = feature_names or tuple(rows[0].keys())
    matrix = np.asarray([[row[name] for name in names] for row in rows], dtype=float)
    targets = np.asarray(labels, dtype=np.int8)
    positives = max(1, int(targets.sum()))
    negatives = max(1, len(targets) - positives)
    sample_weights = np.where(targets == 1, len(targets) / (2 * positives), len(targets) / (2 * negatives))

    classifier = HistGradientBoostingClassifier(
        max_iter=120,
        max_leaf_nodes=23,
        learning_rate=0.08,
        l2_regularization=1.0,
        random_state=42,
    )
    classifier.fit(matrix, targets, sample_weight=sample_weights)
    return PairModel(classifier=classifier, feature_names=names)


def calibrate_pair_model(
    model: PairModel,
    rows: list[dict[str, float]],
    labels: list[int],
) -> None:
    """Fit Platt calibration on a representative, entity-disjoint candidate set."""
    if len(rows) != len(labels):
        raise ValueError("calibration rows and labels must have equal lengths")
    if len(set(labels)) < 2:
        raise ValueError("calibration candidates must include matches and non-matches")
    raw = model.raw_predict_proba(rows).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, max_iter=500, random_state=42)
    calibrator.fit(raw, np.asarray(labels, dtype=np.int8))
    model.calibrator = calibrator


def choose_threshold(
    labels: list[int],
    probabilities: np.ndarray,
    total_true_pairs: int | None = None,
) -> tuple[float, dict[str, float]]:
    probabilities = np.asarray(probabilities, dtype=float)
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics: dict[str, float] = {}
    for threshold in np.linspace(0.05, 0.95, 91):
        predicted = probabilities >= threshold
        if total_true_pairs is None:
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels, predicted, average="binary", zero_division=0
            )
        else:
            tp = sum(int(label == 1 and pred) for label, pred in zip(labels, predicted))
            fp = sum(int(label == 0 and pred) for label, pred in zip(labels, predicted))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / total_true_pairs if total_true_pairs else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1 + 1e-12 or (math.isclose(float(f1), best_f1, abs_tol=1e-12) and threshold > best_threshold):
            best_threshold = float(threshold)
            best_f1 = float(f1)
            best_metrics = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
    return best_threshold, best_metrics


def save_pair_model(model: PairModel, output_dir: Path, metrics: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "pair_model.joblib")
    metadata = {
        "model_version": model.version,
        "feature_names": list(model.feature_names),
        "threshold": model.threshold,
        "calibration": "platt_logistic_regression" if model.calibrator is not None else "none",
        "development_metrics": metrics,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_pair_model(model_path: Path) -> PairModel:
    model = joblib.load(model_path)
    if not isinstance(model, PairModel):
        raise TypeError(f"Unexpected model artifact type at {model_path}")
    return model
