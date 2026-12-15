"""Multi-pass candidate generation; no Cartesian all-record comparison."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable


@dataclass(frozen=True)
class BlockingResult:
    pairs: tuple[tuple[int, int], ...]
    per_rule: dict[str, dict[str, int]]
    oversized_blocks: dict[str, int]


def _block_key(rule: str, row: dict[str, Any]) -> tuple[Any, ...] | None:
    if rule == "phone_birth_year":
        values = (row.get("phone_suffix"), row.get("birth_year"))
    elif rule == "family_birth_year":
        values = (row.get("family_key"), row.get("birth_year"))
    elif rule == "dob_given_key":
        values = (row.get("dob"), row.get("given_key"))
    elif rule == "member_family":
        values = (row.get("member_suffix"), row.get("family_key"))
    elif rule == "given_family_birth_year":
        given = row.get("given_name_norm")
        values = ((given[:1] if given else None), row.get("family_key"), row.get("birth_year"))
    else:
        raise ValueError(f"Unknown blocking rule: {rule}")

    if any(value is None or value == "" for value in values):
        return None
    return values


def generate_candidates(
    normalized_records: list[dict[str, Any]],
    max_block_size: int = 500,
    rules: tuple[str, ...] = (
        "phone_birth_year",
        "family_birth_year",
        "dob_given_key",
        "member_family",
        "given_family_birth_year",
    ),
) -> BlockingResult:
    if max_block_size < 2:
        raise ValueError("max_block_size must be at least 2")

    pair_rules: dict[tuple[int, int], set[str]] = defaultdict(set)
    oversized: dict[str, int] = {}
    per_rule: dict[str, dict[str, int]] = {}

    for rule in rules:
        blocks: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        for index, record in enumerate(normalized_records):
            key = _block_key(rule, record)
            if key is not None:
                blocks[key].append(index)

        raw_pairs = 0
        skipped = 0
        for indexes in blocks.values():
            if len(indexes) > max_block_size:
                skipped += 1
                continue
            for left, right in combinations(indexes, 2):
                pair = (left, right) if left < right else (right, left)
                raw_pairs += 1
                pair_rules[pair].add(rule)
        oversized[rule] = skipped
        per_rule[rule] = {
            "candidate_pairs_before_dedup": raw_pairs,
            "unique_candidate_pairs_added": 0,
            "oversized_blocks_skipped": skipped,
        }

    for rules_for_pair in pair_rules.values():
        for rule in rules_for_pair:
            per_rule[rule]["unique_candidate_pairs_added"] += 1

    return BlockingResult(
        pairs=tuple(sorted(pair_rules)),
        per_rule=per_rule,
        oversized_blocks=oversized,
    )
