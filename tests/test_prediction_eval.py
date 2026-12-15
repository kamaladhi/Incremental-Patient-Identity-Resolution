import csv
from pathlib import Path

from eval.evaluate import evaluate_split


def _write(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_evaluation_checks_partition_metrics_and_cohorts(tmp_path: Path) -> None:
    truth_path = tmp_path / "truth.csv"
    predictions_path = tmp_path / "predictions.csv"
    cohorts_path = tmp_path / "cohorts.csv"
    _write(
        truth_path,
        ("record_id", "entity_id"),
        [
            {"record_id": "r1", "entity_id": "p1"},
            {"record_id": "r2", "entity_id": "p1"},
            {"record_id": "r3", "entity_id": "p2"},
        ],
    )
    _write(
        predictions_path,
        ("record_id", "entity_id"),
        [
            {"record_id": "r1", "entity_id": "g1"},
            {"record_id": "r2", "entity_id": "g1"},
            {"record_id": "r3", "entity_id": "g2"},
        ],
    )
    _write(
        cohorts_path,
        ("entity_id", "cohort"),
        [
            {"entity_id": "p1", "cohort": "family"},
            {"entity_id": "p2", "cohort": "normal"},
        ],
    )

    result = evaluate_split("dev", predictions_path, truth_path, cohorts_path)

    assert result["overall"]["pairwise_f1"] == 1.0
    assert result["by_cohort"]["family"]["pairwise_f1"] == 1.0
