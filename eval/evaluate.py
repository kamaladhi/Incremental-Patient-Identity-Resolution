"""Score saved assignments against a selected truth file; never used for training."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from eval.cluster_metrics import cluster_metrics

ROOT = Path(__file__).resolve().parents[1]


def _read_map(path: Path, key: str, value: str) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row[key]: row[value] for row in csv.DictReader(handle)}


def evaluate_split(
    split: str,
    prediction_path: Path,
    truth_path: Path,
    cohorts_path: Path | None = None,
) -> dict:
    truth = _read_map(truth_path, "record_id", "entity_id")
    predictions = _read_map(prediction_path, "record_id", "entity_id")
    metrics: dict = {"overall": cluster_metrics(truth, predictions)}

    if cohorts_path and cohorts_path.exists():
        entity_cohorts = _read_map(cohorts_path, "entity_id", "cohort")
        record_cohorts = {
            record_id: entity_cohorts[entity_id] for record_id, entity_id in truth.items()
        }
        by_cohort: dict[str, dict[str, str]] = defaultdict(dict)
        for record_id, cohort in record_cohorts.items():
            by_cohort[cohort][record_id] = truth[record_id]
        metrics["by_cohort"] = {
            cohort: cluster_metrics(cohort_truth, {
                record_id: predictions[record_id] for record_id in cohort_truth
            })
            for cohort, cohort_truth in by_cohort.items()
        }

    metrics["split"] = split
    metrics["records"] = len(truth)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--allow-test-evaluation", action="store_true")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--truth", type=Path)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test_evaluation:
        raise SystemExit(
            "Sealed test scoring is opt-in and must happen only after model/policy freeze. "
            "Pass --allow-test-evaluation after predictions are finalized."
        )
    prediction_path = args.predictions or Path("predictions") / f"{args.split}_predictions.csv"
    truth_path = args.truth or Path("data/ground_truth") / f"{args.split}_truth.csv"
    cohort_path = Path("data/ground_truth") / f"{args.split}_cohorts.csv"
    result = evaluate_split(args.split, prediction_path, truth_path, cohort_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
