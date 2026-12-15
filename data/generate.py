"""Generate a reproducible, synthetic multi-source patient matching dataset.

The generator creates entities first, then 1-3 source records per entity. Ground truth
and corruption annotations are written to separate files and must not be used by the
matching application.
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from faker import Faker

SOURCES = ("clinic_a", "lab_b", "pharmacy_c", "clinic_d")
RECORD_FIELDS = (
    "record_id",
    "source_system",
    "source_record_id",
    "record_date",
    "first_name",
    "last_name",
    "date_of_birth",
    "gender",
    "phone",
    "address",
    "member_number_partial",
    "extra_field",
)
TRUTH_FIELDS = ("record_id", "entity_id")
CORRUPTION_FIELDS = ("record_id", "entity_id", "field", "corruption")
COHORT_FIELDS = ("entity_id", "cohort")
NICKNAMES = {
    "Aarav": ("Aru",),
    "Ananya": ("Anu",),
    "Arjun": ("Arju",),
    "Diya": ("Di",),
    "Ishaan": ("Ishu",),
    "Kavya": ("Kavi",),
    "Meera": ("Miri",),
    "Rohan": ("Roh",),
    "Saanvi": ("Sanu",),
    "Vihaan": ("Vihu",),
}


def _format_dob(value: date, source: str, rng: random.Random) -> str:
    formats = {
        "clinic_a": "%Y-%m-%d",
        "lab_b": "%d/%m/%Y",
        "pharmacy_c": "%d-%m-%Y",
        "clinic_d": "%Y%m%d",
    }
    return value.strftime(formats[source])


def _mutate_name(value: str, rng: random.Random) -> tuple[str, str]:
    if len(value) < 4:
        return value, "unchanged"
    operation = rng.choice(("delete", "insert", "transpose"))
    index = rng.randint(1, len(value) - 2)
    if operation == "delete":
        return value[:index] + value[index + 1 :], "name_typo_delete"
    if operation == "insert":
        return value[:index] + value[index] + value[index:], "name_typo_repeat"
    return value[:index] + value[index + 1] + value[index] + value[index + 2 :], "name_typo_transpose"


def _mutate_dob(value: date, rng: random.Random) -> tuple[date, str]:
    choice = rng.random()
    if choice < 0.35:
        return value + timedelta(days=rng.choice((-1, 1))), "dob_day_shift"
    if choice < 0.65 and value.day <= 12:
        return value.replace(month=value.day, day=value.month), "dob_month_day_swap"
    target_year = max(1920, min(2010, value.year + rng.choice((-1, 1))))
    try:
        shifted = value.replace(year=target_year)
    except ValueError:  # February 29 in a non-leap target year.
        shifted = value.replace(year=target_year, day=28)
    return shifted, "dob_year_shift"


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def generate_dataset(entity_count: int, seed: int, output_dir: Path) -> dict[str, int]:
    if entity_count < 5 or entity_count % 5:
        raise ValueError("entity_count must be a positive multiple of 5 and at least 5")

    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    truth: list[dict[str, Any]] = []
    corruptions: list[dict[str, Any]] = []
    cohorts: list[dict[str, str]] = []
    entity_sizes = (1, 2, 2, 2, 3)
    household_addresses: dict[int, str] = {}
    household_surnames: dict[int, str] = {}
    household_phones: dict[int, str] = {}
    twin_bases: dict[int, dict[str, Any]] = {}
    hard_negative_entities = 0

    for entity_number in range(entity_count):
        entity_id = f"ent_{entity_number + 1:07d}"
        household_id = entity_number // 4
        address = household_addresses.setdefault(household_id, fake.address().replace("\n", ", "))
        first_name = fake.first_name()
        last_name = fake.last_name()
        if household_id not in household_surnames:
            household_surnames[household_id] = last_name
        last_name = household_surnames[household_id]
        dob = fake.date_of_birth(minimum_age=1, maximum_age=90)
        gender = rng.choice(("F", "M", "O"))
        phone_digits = "9" + "".join(str(rng.randrange(10)) for _ in range(9))
        if household_id not in household_phones:
            household_phones[household_id] = "9" + "".join(str(rng.randrange(10)) for _ in range(9))
        if rng.random() < 0.15:
            phone_digits = household_phones[household_id]
        member_number = "".join(str(rng.randrange(10)) for _ in range(12))

        # Every hundredth entity pair is a deliberate twin/lookalike negative:
        # same DOB, surname and household, but a different given name.
        pair_number = entity_number // 2
        if entity_number % 100 == 1:
            base = twin_bases.get(pair_number)
            if base is not None:
                last_name = base["last_name"]
                dob = base["dob"]
                address = base["address"]
                phone_digits = base["phone"]
                first_name = base["first_name"] + (
                    "i" if base["first_name"].casefold().endswith("a") else "a"
                )
                hard_negative_entities += 1
        elif entity_number % 100 == 0:
            twin_bases[pair_number] = {
                "first_name": first_name,
                "last_name": last_name,
                "dob": dob,
                "address": address,
                "phone": phone_digits,
            }

        cohorts.append(
            {
                "entity_id": entity_id,
                "cohort": "twin_lookalike" if entity_number % 100 in (0, 1) else "shared_household",
            }
        )

        canonical = {
            "first_name": first_name,
            "last_name": last_name,
            "dob": dob,
            "gender": gender,
            "phone": phone_digits,
            "address": address,
            "member_number": member_number,
        }
        record_count = entity_sizes[entity_number % len(entity_sizes)]
        chosen_sources = list(SOURCES[:])
        rng.shuffle(chosen_sources)
        if record_count == 1:
            selected_sources = chosen_sources[:1]
        elif record_count == 2:
            selected_sources = chosen_sources[:2]
        else:
            # Three records, with a small chance of a same-source duplicate.
            selected_sources = chosen_sources[:2]
            selected_sources.append(chosen_sources[0] if rng.random() < 0.08 else chosen_sources[2])

        for copy_number, source in enumerate(selected_sources, start=1):
            record_id = f"rec_{len(records) + 1:09d}"
            record_date = date(2021, 1, 1) + timedelta(days=rng.randrange(0, 1826))
            row: dict[str, Any] = {
                "record_id": record_id,
                "source_system": source,
                "source_record_id": f"{source}_{entity_number + 1:07d}_{copy_number}",
                "record_date": record_date.isoformat(),
                "first_name": canonical["first_name"],
                "last_name": canonical["last_name"],
                "date_of_birth": _format_dob(canonical["dob"], source, rng),
                "gender": canonical["gender"],
                "phone": canonical["phone"],
                "address": canonical["address"],
                "member_number_partial": canonical["member_number"][-4:],
                "extra_field": "",
            }

            # Source-specific presentation variation, followed by controlled record noise.
            if source == "clinic_a":
                row["phone"] = f"+91-{row['phone'][:5]}-{row['phone'][5:]}"
            elif source == "lab_b":
                row["first_name"] = row["first_name"].upper()
                row["phone"] = f"+91 {row['phone']}"
            elif source == "pharmacy_c":
                row["last_name"] = row["last_name"].upper()
                row["phone"] = f"0{row['phone']}"
            else:
                row["phone"] = f"{row['phone'][:5]} {row['phone'][5:]}"

            if rng.random() < 0.12:
                field = rng.choice(("first_name", "last_name", "phone", "address", "member_number_partial"))
                row[field] = ""
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": field, "corruption": "missing"})
            if rng.random() < 0.10:
                field = rng.choice(("first_name", "last_name"))
                value, kind = _mutate_name(str(row[field]), rng)
                row[field] = value
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": field, "corruption": kind})
            if rng.random() < 0.03:
                row["first_name"], row["last_name"] = row["last_name"], row["first_name"]
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "first_name,last_name", "corruption": "name_parts_swapped"})
            if rng.random() < 0.035 and row["first_name"]:
                row["first_name"] = f"{row['first_name'][0]}."
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "first_name", "corruption": "first_name_initial"})
            if rng.random() < 0.04:
                value = str(row["first_name"])
                nicknames = NICKNAMES.get(value.title())
                if nicknames:
                    row["first_name"] = rng.choice(nicknames)
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "first_name", "corruption": "nickname"})
            if rng.random() < 0.06:
                mutated, kind = _mutate_dob(canonical["dob"], rng)
                row["date_of_birth"] = _format_dob(mutated, source, rng)
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "date_of_birth", "corruption": kind})
            if rng.random() < 0.045 and row["phone"]:
                digits = "".join(char for char in row["phone"] if char.isdigit())
                if digits:
                    position = rng.randrange(len(digits))
                    replacement = str((int(digits[position]) + rng.randrange(1, 10)) % 10)
                    row["phone"] = digits[:position] + replacement + digits[position + 1 :]
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "phone", "corruption": "phone_digit_change"})
            if rng.random() < 0.07 and row["member_number_partial"]:
                digits = list(row["member_number_partial"])
                position = rng.randrange(len(digits))
                digits[position] = str((int(digits[position]) + rng.randrange(1, 10)) % 10)
                row["member_number_partial"] = "".join(digits)
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "member_number_partial", "corruption": "member_suffix_digit_change"})
            if rng.random() < 0.08:
                row["address"] = fake.address().replace("\n", ", ")
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "address", "corruption": "old_or_changed_address"})

            records.append(row)
            truth.append({"record_id": record_id, "entity_id": entity_id})

    _write_csv(output_dir / "records.csv", RECORD_FIELDS, records)
    _write_csv(output_dir / "truth.csv", TRUTH_FIELDS, truth)
    _write_csv(output_dir / "corruptions.csv", CORRUPTION_FIELDS, corruptions)
    _write_csv(output_dir / "cohorts.csv", COHORT_FIELDS, cohorts)

    return {
        "entities": entity_count,
        "records": len(records),
        "corruption_events": len(corruptions),
        "hard_negative_entities": hard_negative_entities,
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entities", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    args = parser.parse_args()
    summary = generate_dataset(args.entities, args.seed, args.output)
    print("Synthetic data generated:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
