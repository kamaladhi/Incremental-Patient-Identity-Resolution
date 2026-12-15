"""Create required entity assignments for a split without reading its truth file."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from app.matching.inference import match_records
from app.matching.model import load_pair_model

ROOT = Path(__file__).resolve().parents[1]


def _read_records(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def predict_split(
    split: str,
    records_path: Path,
    model_path: Path,
    output_path: Path,
) -> dict[str, int]:
    records = _read_records(records_path)
    model = load_pair_model(model_path)
    _, blocking, grouping = match_records(records, model)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("record_id", "entity_id"))
        writer.writeheader()
        writer.writerows(
            {"record_id": record["record_id"], "entity_id": entity_id}
            for record, entity_id in zip(records, grouping.assignments)
        )

    return {
        "split": split,
        "records": len(records),
        "candidate_pairs": len(blocking.pairs),
        "review_cases": len(grouping.review_cases),
        "entity_groups": len(set(grouping.assignments)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--records", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/pair_model.joblib"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records_path = args.records or Path("data/splits") / f"{args.split}_records.csv"
    output_path = args.output or Path("predictions") / f"{args.split}_predictions.csv"
    summary = predict_split(args.split, records_path, args.model, output_path)
    print(summary)


if __name__ == "__main__":
    main()
