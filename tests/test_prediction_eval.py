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


def test_dev_ablations_produces_ablation_and_workload_tables(tmp_path: Path) -> None:
    from data.generate import generate_dataset
    from data.split import split_dataset
    from app.matching.blocking import generate_candidates
    from app.matching.features import feature_rows
    from app.matching.model import fit_pair_model, save_pair_model
    from app.matching.normalize import normalize_record
    from eval.ablations import run_dev_ablations

    generated = tmp_path / "gen"
    splits = tmp_path / "splits"
    truth_dir = tmp_path / "truth"
    models_dir = tmp_path / "models"
    generate_dataset(entity_count=200, seed=7, output_dir=generated)
    split_dataset(
        generated / "records.csv",
        generated / "truth.csv",
        splits,
        truth_dir,
        seed=11,
        corruptions_path=generated / "corruptions.csv",
        cohorts_path=generated / "cohorts.csv",
    )

    with (splits / "train_records.csv").open(newline="", encoding="utf-8") as handle:
        train_raw = list(csv.DictReader(handle))
    with (truth_dir / "train_truth.csv").open(newline="", encoding="utf-8") as handle:
        train_truth = {row["record_id"]: row["entity_id"] for row in csv.DictReader(handle)}

    train_norm = [
        {**row, **normalize_record(row), "record_id": row["record_id"], "source_system": row["source_system"]}
        for row in train_raw
    ]
    blocking = generate_candidates(train_norm)
    rows = feature_rows(train_norm, blocking.pairs)
    labels = [
        int(train_truth[train_norm[a]["record_id"]] == train_truth[train_norm[b]["record_id"]])
        for a, b in blocking.pairs
    ]
    model = fit_pair_model(rows, labels)
    model.threshold = 0.7
    save_pair_model(model, models_dir, {"development": {"rules_baseline": {"selected_threshold_from_oof": 0.4}}})

    report = run_dev_ablations(
        splits / "dev_records.csv",
        truth_dir / "dev_truth.csv",
        models_dir / "pair_model.joblib",
        models_dir / "metadata.json",
    )

    assert {"exact_id_baseline", "rules_baseline_guarded", "hgb_connected_components", "hgb_guarded_clustering"}.issubset(
        report["ablations"]
    )
    assert len(report["workload_vs_f1_curve"]) >= 5
