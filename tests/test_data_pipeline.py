from pathlib import Path

import random
from datetime import date

from data.generate import _mutate_dob, generate_dataset
from data.split import split_dataset


def test_generator_and_split_keep_entities_disjoint(tmp_path: Path) -> None:
    generated = tmp_path / "generated"
    split = tmp_path / "splits"
    truth_output = tmp_path / "truth"

    summary = generate_dataset(entity_count=100, seed=12, output_dir=generated)
    assert summary["records"] == 200

    split_summary = split_dataset(
        generated / "records.csv",
        generated / "truth.csv",
        split,
        truth_output,
        seed=21,
        corruptions_path=generated / "corruptions.csv",
    )

    assert split_summary["train"]["records"] == 140
    assert split_summary["dev"]["records"] == 20
    assert split_summary["test"]["records"] == 40

    entities_by_split = {}
    for name in ("train", "dev", "test"):
        import csv

        with (truth_output / f"{name}_truth.csv").open(newline="", encoding="utf-8") as handle:
            entities_by_split[name] = {row["entity_id"] for row in csv.DictReader(handle)}
    assert entities_by_split["train"].isdisjoint(entities_by_split["dev"])
    assert entities_by_split["train"].isdisjoint(entities_by_split["test"])
    assert entities_by_split["dev"].isdisjoint(entities_by_split["test"])


def test_dob_year_corruption_handles_leap_day() -> None:
    mutated, corruption = _mutate_dob(date(2000, 2, 29), random.Random(2))

    assert corruption in {"dob_day_shift", "dob_year_shift"}
    assert mutated.month in range(1, 13)
