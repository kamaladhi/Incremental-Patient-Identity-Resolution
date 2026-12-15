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
COHORT_FIELDS = ("entity_id", "cohort", "household_id")
COMMON_GIVEN_NAMES = (
    "Aarav",
    "Aditya",
    "Ananya",
    "Arjun",
    "Diya",
    "Ishaan",
    "Kavya",
    "Meera",
    "Neha",
    "Priya",
    "Rahul",
    "Rohan",
    "Saanvi",
    "Vihaan",
    "Vikram",
)
NICKNAMES = {
    "Aarav": ("Aru", "Aav"),
    "Aditya": ("Adi", "Adit"),
    "Ananya": ("Anu", "Ana"),
    "Arjun": ("Arju", "Aj"),
    "Diya": ("Di", "Dia"),
    "Ishaan": ("Ishu", "Ish"),
    "Kavya": ("Kavi", "Kav"),
    "Meera": ("Miri", "Meeru"),
    "Neha": ("Neh", "Nehu"),
    "Priya": ("Piyu", "Pri"),
    "Rahul": ("Rahu", "Rul"),
    "Rohan": ("Roh", "Ro"),
    "Saanvi": ("Sanu", "Sanvi"),
    "Vihaan": ("Vihu", "Vih"),
    "Vikram": ("Vik", "Vicky"),
}
COMMON_SURNAMES = (
    "Sharma",
    "Verma",
    "Gupta",
    "Patel",
    "Kumar",
    "Singh",
    "Yadav",
    "Reddy",
    "Nair",
    "Iyer",
    "Joshi",
    "Mehta",
    "Mishra",
    "Chopra",
)
TWIN_GIVEN_PAIRS = (
    ("Aarav", "Aarnav"),
    ("Aditya", "Adit"),
    ("Ananya", "Anannya"),
    ("Arjun", "Arnav"),
    ("Diya", "Riya"),
    ("Ishaan", "Ishan"),
    ("Kavya", "Kavyan"),
    ("Meera", "Mira"),
    ("Neha", "Sneha"),
    ("Priya", "Divya"),
    ("Rahul", "Rakul"),
    ("Rohan", "Mohan"),
    ("Saanvi", "Sanvi"),
    ("Vihaan", "Vihan"),
    ("Vikram", "Vikrant"),
)
TWIN_GIVEN_LOOKUP = {left: right for left, right in TWIN_GIVEN_PAIRS} | {
    right: left for left, right in TWIN_GIVEN_PAIRS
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
    operation = rng.choice(("delete", "insert", "transpose", "vowel_swap"))
    index = rng.randint(1, len(value) - 2)
    if operation == "delete":
        return value[:index] + value[index + 1 :], "name_typo_delete"
    if operation == "insert":
        return value[:index] + value[index] + value[index:], "name_typo_repeat"
    if operation == "vowel_swap":
        vowels = {"a": "e", "e": "i", "i": "e", "o": "u", "u": "o"}
        for pos in range(1, len(value) - 1):
            lower = value[pos].lower()
            if lower in vowels:
                repl = vowels[lower].upper() if value[pos].isupper() else vowels[lower]
                return value[:pos] + repl + value[pos + 1 :], "name_typo_vowel_swap"
    return value[:index] + value[index + 1] + value[index] + value[index + 2 :], "name_typo_transpose"


def _mutate_phone(phone_raw: str, rng: random.Random) -> str:
    digits = "".join(char for char in phone_raw if char.isdigit())
    if not digits:
        return phone_raw
    position = rng.randrange(len(digits))
    replacement = str((int(digits[position]) + rng.randrange(1, 10)) % 10)
    return digits[:position] + replacement + digits[position + 1 :]


def _mutate_member(member_raw: str, rng: random.Random) -> str:
    digits = list(member_raw)
    if not digits:
        return member_raw
    position = rng.randrange(len(digits))
    digits[position] = str((int(digits[position]) + rng.randrange(1, 10)) % 10)
    return "".join(digits)


def _twin_first_name(base_first: str, rng: random.Random) -> str:
    if base_first in TWIN_GIVEN_LOOKUP:
        return TWIN_GIVEN_LOOKUP[base_first]
    if len(base_first) >= 4:
        suffix = "i" if base_first.casefold().endswith("a") else "a"
        return base_first[:-1] + suffix if rng.random() < 0.5 else base_first + suffix
    return base_first + "a"


def _mutate_dob(value: date, rng: random.Random) -> tuple[date, str]:
    choice = rng.random()
    if choice < 0.35:
        return value + timedelta(days=rng.choice((-1, 1))), "dob_day_shift"
    if choice < 0.65 and value.day <= 12:
        return value.replace(month=value.day, day=value.month), "dob_month_day_swap"
    target_year = max(1920, min(2010, value.year + rng.choice((-1, 1))))
    try:
        shifted = value.replace(year=target_year)
    except ValueError:
        shifted = value.replace(year=target_year, day=28)
    return shifted, "dob_year_shift"


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _shift_dob_years(value: date, years: int) -> date:
    target_year = max(1920, min(2020, value.year + years))
    try:
        return value.replace(year=target_year)
    except ValueError:
        return value.replace(year=target_year, day=28)


def _format_ambiguous_dob(value: date, source: str) -> str:
    if source == "lab_b":
        return value.strftime("%m/%d/%Y")
    if source == "pharmacy_c":
        return value.strftime("%Y-%d-%m")
    if source == "clinic_a":
        return value.strftime("%d/%m/%Y")
    return value.strftime("%d-%m-%Y")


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
    block_addresses: dict[int, str] = {}
    block_surnames: dict[int, str] = {}
    block_phones: dict[int, str] = {}
    block_anchors: dict[int, dict[str, Any]] = {}
    hard_negative_entities = 0

    for entity_number in range(entity_count):
        entity_id = f"ent_{entity_number + 1:07d}"
        household_group = entity_number // 10
        slot = entity_number % 10
        sub_household = household_group * 2 + (0 if slot < 5 else 1)

        address = block_addresses.setdefault(sub_household, fake.address().replace("\n", ", "))
        if sub_household not in block_surnames:
            block_surnames[sub_household] = (
                rng.choice(COMMON_SURNAMES) if rng.random() < 0.45 else fake.last_name()
            )
        last_name = block_surnames[sub_household]
        first_name = (
            rng.choice(COMMON_GIVEN_NAMES) if rng.random() < 0.45 else fake.first_name()
        )
        dob = fake.date_of_birth(minimum_age=1, maximum_age=90)
        gender = rng.choice(("F", "M", "O"))
        if sub_household not in block_phones:
            block_phones[sub_household] = "9" + "".join(str(rng.randrange(10)) for _ in range(9))
        phone_digits = (
            block_phones[sub_household]
            if rng.random() < 0.30
            else "9" + "".join(str(rng.randrange(10)) for _ in range(9))
        )
        member_number = "".join(str(rng.randrange(10)) for _ in range(12))

        cohort = "common_surname" if last_name in COMMON_SURNAMES else "shared_household"

        if household_group % 2 == 0 and slot == 1:
            block_anchors[household_group] = {
                "first_name": first_name,
                "last_name": last_name,
                "dob": dob,
                "address": address,
                "phone": phone_digits,
            }
            cohort = "twin_lookalike"
        elif household_group % 2 == 0 and slot == 2:
            anchor = block_anchors[household_group]
            last_name = anchor["last_name"]
            dob = anchor["dob"]
            address = anchor["address"]
            phone_digits = anchor["phone"] if rng.random() < 0.85 else phone_digits
            first_name = _twin_first_name(anchor["first_name"], rng)
            cohort = "twin_lookalike"
            hard_negative_entities += 1
        elif slot in (3, 4):
            if household_group not in block_anchors:
                block_anchors[household_group] = {
                    "first_name": first_name,
                    "last_name": last_name,
                    "dob": dob,
                    "address": address,
                    "phone": block_phones[sub_household],
                }
            anchor = block_anchors[household_group]
            last_name = anchor["last_name"]
            address = anchor["address"]
            phone_digits = anchor["phone"] if rng.random() < 0.75 else phone_digits
            year_offset = rng.choice((-28, -24, -4, -2, 2, 4, 24, 28))
            dob = _shift_dob_years(anchor["dob"], year_offset)
            if rng.random() < 0.35 and first_name[0] != anchor["first_name"][0]:
                same_initial = [n for n in COMMON_GIVEN_NAMES if n[0] == anchor["first_name"][0]]
                if same_initial:
                    first_name = rng.choice(same_initial)
            cohort = "family_lookalike"
            hard_negative_entities += 1
        elif slot in (7, 8) and (household_group % 4 != 0 or slot == 8):
            cohort = "sparse"

        cohorts.append(
            {
                "entity_id": entity_id,
                "cohort": cohort,
                "household_id": f"hh_{household_group:06d}",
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
            selected_sources = chosen_sources[:2]
            selected_sources.append(chosen_sources[0] if rng.random() < 0.10 else chosen_sources[2])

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

            is_sparse = cohort == "sparse"

            if rng.random() < 0.12:
                row["address"] = fake.address().replace("\n", ", ")
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "address", "corruption": "old_or_changed_address"})
                if rng.random() < 0.70:
                    if rng.random() < 0.50:
                        row["phone"] = ""
                        corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "phone", "corruption": "missing_after_move"})
                    else:
                        row["phone"] = "9" + "".join(str(rng.randrange(10)) for _ in range(9))
                        corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "phone", "corruption": "changed_phone"})
                if rng.random() < 0.45:
                    row["member_number_partial"] = ""
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "member_number_partial", "corruption": "missing"})

            if rng.random() < 0.14:
                name_op = rng.random()
                if name_op < 0.45:
                    field = rng.choice(("first_name", "last_name"))
                    value, kind = _mutate_name(str(row[field]), rng)
                    row[field] = value
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": field, "corruption": kind})
                elif name_op < 0.70:
                    nicknames = NICKNAMES.get(canonical["first_name"].title())
                    if nicknames:
                        row["first_name"] = rng.choice(nicknames)
                        corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "first_name", "corruption": "nickname"})
                elif name_op < 0.85 and row["first_name"]:
                    row["first_name"] = f"{row['first_name'][0]}."
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "first_name", "corruption": "first_name_initial"})
                else:
                    row["first_name"], row["last_name"] = row["last_name"], row["first_name"]
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "first_name,last_name", "corruption": "name_parts_swapped"})

                if rng.random() < 0.45 and row["date_of_birth"]:
                    mutated, kind = _mutate_dob(canonical["dob"], rng)
                    row["date_of_birth"] = _format_dob(mutated, source, rng)
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "date_of_birth", "corruption": kind})
                elif rng.random() < 0.40 and row["member_number_partial"]:
                    row["member_number_partial"] = _mutate_member(str(row["member_number_partial"]), rng)
                    corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "member_number_partial", "corruption": "member_suffix_digit_change"})

            dob_roll = rng.random()
            if (is_sparse and dob_roll < 0.18) or (not is_sparse and dob_roll < 0.025):
                row["date_of_birth"] = ""
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "date_of_birth", "corruption": "missing"})
            elif (is_sparse and dob_roll < 0.60) or (not is_sparse and dob_roll < 0.085):
                row["date_of_birth"] = str(canonical["dob"].year)
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "date_of_birth", "corruption": "dob_year_only"})
            elif rng.random() < 0.035:
                row["date_of_birth"] = _format_ambiguous_dob(canonical["dob"], source)
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "date_of_birth", "corruption": "dob_ambiguous_format"})

            drop_pool = ["phone", "address", "member_number_partial", "gender", "first_name"]
            if is_sparse:
                drop_count = rng.choice((1, 2, 2, 3))
                for field in rng.sample(drop_pool, k=drop_count):
                    if row[field]:
                        row[field] = ""
                        corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": field, "corruption": "missing"})
            else:
                if rng.random() < 0.18:
                    drop_count = 2 if rng.random() < 0.28 else 1
                    for field in rng.sample(drop_pool, k=drop_count):
                        if row[field]:
                            row[field] = ""
                            corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": field, "corruption": "missing"})

            if rng.random() < 0.08 and row["first_name"] and "." not in str(row["first_name"]):
                value, kind = _mutate_name(str(row["first_name"]), rng)
                row["first_name"] = value
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "first_name", "corruption": kind})
            if rng.random() < 0.06 and row["phone"]:
                row["phone"] = _mutate_phone(str(row["phone"]), rng)
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "phone", "corruption": "phone_digit_change"})
            if rng.random() < 0.07 and row["member_number_partial"]:
                row["member_number_partial"] = _mutate_member(str(row["member_number_partial"]), rng)
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "member_number_partial", "corruption": "member_suffix_digit_change"})
            if rng.random() < 0.05 and row["date_of_birth"] and len(str(row["date_of_birth"])) > 4:
                mutated, kind = _mutate_dob(canonical["dob"], rng)
                row["date_of_birth"] = _format_dob(mutated, source, rng)
                corruptions.append({"record_id": record_id, "entity_id": entity_id, "field": "date_of_birth", "corruption": kind})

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
