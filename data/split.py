"""Split synthetic records by entity, keeping evaluation truth outside matcher inputs."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

SPLITS = {"train": 0.70, "dev": 0.10, "test": 0.20}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _allocate(ids: list[str], rng: random.Random) -> dict[str, list[str]]:
    values = list(ids)
    rng.shuffle(values)
    total = len(values)
    train_end = int(total * SPLITS["train"])
    dev_end = train_end + int(total * SPLITS["dev"])
    return {
        "train": values[:train_end],
        "dev": values[train_end:dev_end],
        "test": values[dev_end:],
    }


def split_dataset(
    records_path: Path,
    truth_path: Path,
    output_dir: Path,
    truth_output_dir: Path,
    seed: int,
    corruptions_path: Path | None = None,
    cohorts_path: Path | None = None,
) -> dict[str, dict[str, int]]:
    record_fields, records = read_csv(records_path)
    _, truth = read_csv(truth_path)
    truth_by_record = {row["record_id"]: row["entity_id"] for row in truth}
    if len(truth_by_record) != len(truth):
        raise ValueError("truth.csv contains duplicate record_id values")
    if {row["record_id"] for row in records} != set(truth_by_record):
        raise ValueError("records.csv and truth.csv do not contain the same record IDs")

    entities_by_size: dict[int, list[str]] = defaultdict(list)
    records_by_entity: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        records_by_entity[truth_by_record[row["record_id"]]].append(row)
    for entity_id, entity_records in records_by_entity.items():
        entities_by_size[len(entity_records)].append(entity_id)

    cohorts_by_entity: dict[str, str] = {}
    households_by_entity: dict[str, str] = {}
    if cohorts_path and cohorts_path.exists():
        _, cohort_rows = read_csv(cohorts_path)
        cohorts_by_entity = {row["entity_id"]: row["cohort"] for row in cohort_rows}
        if cohort_rows and "household_id" in cohort_rows[0]:
            households_by_entity = {
                row["entity_id"]: row["household_id"]
                for row in cohort_rows
                if row.get("household_id")
            }

    rng = random.Random(seed)
    entity_splits = {name: set() for name in SPLITS}
    if len(households_by_entity) == len(records_by_entity):
        entities_by_household: dict[str, list[str]] = defaultdict(list)
        for entity_id, household_id in households_by_entity.items():
            entities_by_household[household_id].append(entity_id)
        households_by_record_count: dict[int, list[str]] = defaultdict(list)
        for household_id, member_entities in entities_by_household.items():
            record_total = sum(len(records_by_entity[eid]) for eid in member_entities)
            households_by_record_count[record_total].append(household_id)
        for household_ids in households_by_record_count.values():
            allocated = _allocate(household_ids, rng)
            for split_name, assigned_households in allocated.items():
                for household_id in assigned_households:
                    entity_splits[split_name].update(entities_by_household[household_id])
    else:
        for entity_ids in entities_by_size.values():
            allocated = _allocate(entity_ids, rng)
            for split_name, assigned in allocated.items():
                entity_splits[split_name].update(assigned)

    rows_by_split: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    truth_by_split: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    for entity_id, entity_records in records_by_entity.items():
        split_name = next(name for name, members in entity_splits.items() if entity_id in members)
        rows_by_split[split_name].extend(entity_records)
        truth_by_split[split_name].extend(
            {"record_id": row["record_id"], "entity_id": entity_id} for row in entity_records
        )

    corruption_by_split: dict[str, list[dict[str, str]]] = {name: [] for name in SPLITS}
    if corruptions_path and corruptions_path.exists():
        _, corruption_rows = read_csv(corruptions_path)
        for row in corruption_rows:
            entity_id = row["entity_id"]
            split_name = next(name for name, members in entity_splits.items() if entity_id in members)
            corruption_by_split[split_name].append(row)

    summary: dict[str, dict[str, int]] = {}
    for split_name in SPLITS:
        rows_by_split[split_name].sort(key=lambda row: row["record_id"])
        write_csv(output_dir / f"{split_name}_records.csv", record_fields, rows_by_split[split_name])
        write_csv(truth_output_dir / f"{split_name}_truth.csv", ["record_id", "entity_id"], truth_by_split[split_name])
        if cohorts_by_entity:
            write_csv(
                truth_output_dir / f"{split_name}_cohorts.csv",
                ["entity_id", "cohort"],
                [
                    {"entity_id": entity_id, "cohort": cohorts_by_entity[entity_id]}
                    for entity_id in sorted(entity_splits[split_name])
                ],
            )
        if corruptions_path:
            write_csv(
                truth_output_dir / f"{split_name}_corruptions.csv",
                ["record_id", "entity_id", "field", "corruption"],
                corruption_by_split[split_name],
            )
        summary[split_name] = {
            "entities": len(entity_splits[split_name]),
            "records": len(rows_by_split[split_name]),
        }

    manifest = {"seed": seed, "fractions": SPLITS, "splits": summary}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("data/generated/records.csv"))
    parser.add_argument("--truth", type=Path, default=Path("data/generated/truth.csv"))
    parser.add_argument("--corruptions", type=Path, default=Path("data/generated/corruptions.csv"))
    parser.add_argument("--cohorts", type=Path, default=Path("data/generated/cohorts.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    parser.add_argument("--truth-output", type=Path, default=Path("data/ground_truth"))
    parser.add_argument("--seed", type=int, default=420)
    args = parser.parse_args()
    summary = split_dataset(
        args.records,
        args.truth,
        args.output,
        args.truth_output,
        args.seed,
        args.corruptions,
        args.cohorts,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
