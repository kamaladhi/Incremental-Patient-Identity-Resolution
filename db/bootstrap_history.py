"""Cluster an initial history split and persist current entity links without truth."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from app.matching.inference import match_records
from app.matching.model import load_pair_model
from db.persist_match import persist_match_result


def read_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def bootstrap_history(
    records_path: Path,
    model_path: Path,
    assignments_path: Path | None = None,
) -> dict:
    records = read_records(records_path)
    model = load_pair_model(model_path)
    _, blocking, grouping = match_records(records, model)
    persisted = persist_match_result(
        records,
        grouping.assignments,
        grouping.accepted_edges,
        grouping.review_cases,
        model.version,
    )
    if assignments_path:
        assignments_path.parent.mkdir(parents=True, exist_ok=True)
        with assignments_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("record_id", "entity_id"))
            writer.writeheader()
            writer.writerows(
                {"record_id": record_id, "entity_id": entity_id}
                for record_id, entity_id in persisted["assignments"].items()
            )
    return {
        "records": len(records),
        "candidate_pairs": len(blocking.pairs),
        "accepted_edges": len(grouping.accepted_edges),
        "review_cases": len(grouping.review_cases),
        **persisted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("data/splits/train_records.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/pair_model.joblib"))
    parser.add_argument("--assignments-output", type=Path)
    args = parser.parse_args()
    print(json.dumps(bootstrap_history(args.records, args.model, args.assignments_output), indent=2))


if __name__ == "__main__":
    main()
