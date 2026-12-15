"""Create a separate source-E late batch from synthetic training history."""
from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from faker import Faker

from app.matching.normalize import normalize_record
from app.sources.source_e import adapt_source_e

RAW_FIELDS = (
    "record_id",
    "registry_id",
    "received_on",
    "patient_name",
    "birth_date",
    "sex_code",
    "mobile_number",
    "residential_address",
    "member_ref",
    "program_id",
)
TRUTH_FIELDS = ("record_id", "entity_id")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def generate_late_batch(
    history_path: Path,
    history_truth_path: Path,
    output_dir: Path,
    known_count: int = 5_000,
    new_count: int = 1_000,
    seed: int = 123,
) -> dict[str, int]:
    history = _read(history_path)
    truth_rows = _read(history_truth_path)
    entity_by_record = {row["record_id"]: row["entity_id"] for row in truth_rows}
    records_by_entity: dict[str, list[dict[str, str]]] = {}
    for row in history:
        records_by_entity.setdefault(entity_by_record[row["record_id"]], []).append(row)
    entities = list(records_by_entity)
    if known_count > len(entities):
        raise ValueError("known_count cannot exceed the number of history entities")

    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    selected = rng.sample(entities, known_count)
    late_rows: list[dict[str, Any]] = []
    late_truth: list[dict[str, str]] = []
    known_seen: set[str] = set()

    for index, entity_id in enumerate(selected, start=1):
        source = rng.choice(records_by_entity[entity_id])
        normalized = normalize_record(source)
        base_name = " ".join(
            part for part in (normalized.get("given_name_norm"), normalized.get("family_name_norm")) if part
        )
        dob = normalized.get("dob") or fake.date_of_birth(minimum_age=1, maximum_age=90)
        phone = normalized.get("phone_norm") or ("9" + "".join(str(rng.randrange(10)) for _ in range(9)))
        member = source.get("member_number_partial", "")
        late_id = f"late_known_{index:07d}"
        late_rows.append(
            {
                "record_id": late_id,
                "registry_id": f"REG-{seed}-{index:07d}",
                "received_on": (date(2026, 1, 1) + timedelta(days=index % 365)).isoformat(),
                "patient_name": base_name.title(),
                "birth_date": dob.strftime("%m/%d/%Y"),
                "sex_code": source.get("gender", ""),
                "mobile_number": f"+91 {phone}",
                "residential_address": source.get("address", ""),
                "member_ref": f"MEM-{member}",
                "program_id": f"BEN-{rng.randrange(1000, 9999)}",
            }
        )
        late_truth.append({"record_id": late_id, "entity_id": entity_id})
        known_seen.add(entity_id)

    for index in range(1, new_count + 1):
        late_id = f"late_new_{index:07d}"
        first, last = fake.first_name(), fake.last_name()
        dob = fake.date_of_birth(minimum_age=1, maximum_age=90)
        late_rows.append(
            {
                "record_id": late_id,
                "registry_id": f"REG-{seed}-NEW-{index:07d}",
                "received_on": date(2026, 1, 1).isoformat(),
                "patient_name": f"{first} {last}",
                "birth_date": dob.strftime("%m/%d/%Y"),
                "sex_code": rng.choice(("F", "M", "O")),
                "mobile_number": "9" + "".join(str(rng.randrange(10)) for _ in range(9)),
                "residential_address": fake.address().replace("\n", ", "),
                "member_ref": f"MEM-{rng.randrange(10**8, 10**9)}",
                "program_id": f"BEN-{rng.randrange(1000, 9999)}",
            }
        )
        late_truth.append({"record_id": late_id, "entity_id": f"late_entity_{index:07d}"})

    _write(output_dir / "source_e_late.csv", RAW_FIELDS, late_rows)
    _write(output_dir / "source_e_truth.csv", TRUTH_FIELDS, late_truth)
    return {"late_records": len(late_rows), "known_entities": known_count, "new_entities": new_count, "seed": seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/splits/train_records.csv"))
    parser.add_argument("--history-truth", type=Path, default=Path("data/ground_truth/train_truth.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/generated_late"))
    parser.add_argument("--known", type=int, default=5_000)
    parser.add_argument("--new", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    print(
        generate_late_batch(
            args.history,
            args.history_truth,
            args.output,
            args.known,
            args.new,
            args.seed,
        )
    )


if __name__ == "__main__":
    main()
