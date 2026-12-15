"""Conservative entity grouping from scored candidate edges."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.matching.features import pair_features


@dataclass
class GroupingResult:
    assignments: list[str]
    review_cases: list[dict[str, Any]]
    accepted_edges: list[dict[str, Any]]
    rejected_edges: list[dict[str, Any]]


def _lookalike_conflict(left: dict[str, Any], right: dict[str, Any]) -> bool:
    features = pair_features(left, right)
    return bool(
        features["dob_exact"]
        and features["address_similarity"] >= 0.90
        and features["family_exact"]
        and features["given_similarity"] < 0.98
        and features["member_suffix_conflict"]
    )


def _reason_codes(left: dict[str, Any], right: dict[str, Any], score: float) -> list[str]:
    features = pair_features(left, right)
    reasons: list[str] = []
    for key, code in (
        ("phone_exact", "EXACT_PHONE"),
        ("member_suffix_agree", "MEMBER_SUFFIX_AGREE"),
        ("dob_exact", "DOB_EXACT"),
        ("family_exact", "FAMILY_EXACT"),
        ("nickname_agreement", "NICKNAME_AGREE"),
    ):
        if features[key]:
            reasons.append(code)
    if features["dob_missing_left"] or features["dob_missing_right"]:
        reasons.append("DOB_MISSING")
    if features["member_suffix_conflict"]:
        reasons.append("MEMBER_SUFFIX_CONFLICT")
    if features["gender_conflict"]:
        reasons.append("GENDER_CONFLICT")
    if features["address_similarity"] >= 0.90 and not features["phone_exact"]:
        reasons.append("SHARED_ADDRESS_POSSIBLE")
    if _lookalike_conflict(left, right):
        reasons.append("LOOKALIKE_CONFLICT")
    if score < 0.5:
        reasons.append("LOW_SCORE")
    return reasons or ["FUZZY_EVIDENCE"]


def group_candidates(
    records: list[dict[str, Any]],
    pairs: tuple[tuple[int, int], ...],
    probabilities: list[float],
    auto_threshold: float,
    review_threshold: float | None = None,
    bridge_margin: float = 0.12,
) -> GroupingResult:
    if len(pairs) != len(probabilities):
        raise ValueError("candidate pairs and probabilities must have equal lengths")
    if not 0 <= auto_threshold <= 1:
        raise ValueError("auto_threshold must be between 0 and 1")
    review_threshold = (
        max(0.0, auto_threshold * 0.5) if review_threshold is None else review_threshold
    )
    if not 0 <= review_threshold <= auto_threshold:
        raise ValueError("review_threshold must be between 0 and auto_threshold")

    parents = list(range(len(records)))
    members = {index: {index} for index in range(len(records))}
    cannot_link: set[tuple[int, int]] = {
        pair
        for pair in pairs
        if _lookalike_conflict(records[pair[0]], records[pair[1]])
    }
    review_cases: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    def find(item: int) -> int:
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    edges = sorted(zip(pairs, probabilities), key=lambda item: (-item[1], item[0]))
    bridge_threshold = min(0.995, auto_threshold + bridge_margin)

    for (left_index, right_index), probability in edges:
        left, right = records[left_index], records[right_index]
        pair = (left_index, right_index)
        conflict = pair in cannot_link

        detail = {
            "record_a": left.get("record_id"),
            "record_b": right.get("record_id"),
            "score": float(probability),
            "reason_codes": _reason_codes(left, right, float(probability)),
        }
        if conflict:
            detail["queue_reason"] = "lookalike_hard_conflict"
            review_cases.append(detail)
            rejected.append(detail)
            continue
        if probability < auto_threshold:
            if probability >= review_threshold or conflict:
                detail["queue_reason"] = "below_auto_threshold" if not conflict else "lookalike_conflict"
                review_cases.append(detail)
            continue

        root_left, root_right = find(left_index), find(right_index)
        if root_left == root_right:
            accepted.append(detail)
            continue

        left_members, right_members = members[root_left], members[root_right]
        cross_conflict = any(
            (a, b) in cannot_link or (b, a) in cannot_link
            for a in left_members
            for b in right_members
        )
        if cross_conflict:
            detail["queue_reason"] = "cluster_contains_lookalike_conflict"
            review_cases.append(detail)
            rejected.append(detail)
            continue

        if len(left_members) > 1 and len(right_members) > 1 and probability < bridge_threshold:
            detail["queue_reason"] = "weak_cluster_bridge"
            review_cases.append(detail)
            rejected.append(detail)
            continue

        # Deterministic union: root with the lowest record index remains canonical.
        new_root, old_root = sorted((root_left, root_right))
        parents[old_root] = new_root
        members[new_root] = left_members | right_members
        del members[old_root]
        accepted.append(detail)

    assignments: list[str] = [""] * len(records)
    for index, record in enumerate(records):
        root = find(index)
        canonical_record_id = min(
            str(records[member].get("record_id", member)) for member in members[root]
        )
        assignments[index] = f"entity_{canonical_record_id}"

    return GroupingResult(assignments, review_cases, accepted, rejected)
