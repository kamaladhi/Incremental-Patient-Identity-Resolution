import pytest
from datetime import date

from app.matching.cluster import group_candidates
from eval.cluster_metrics import cluster_metrics


def _record(record_id: str, entity: str, first: str, member: str) -> dict:
    return {
        "record_id": record_id,
        "entity_id": entity,
        "source_system": "clinic_a",
        "given_name_norm": first,
        "family_name_norm": "kumar",
        "full_name_norm": f"{first} kumar",
        "family_key": "K560",
        "dob": date(1990, 1, 1),
        "gender": "F",
        "phone_norm": "9876543210",
        "phone_suffix": "6543210",
        "address_norm": "12 main street",
        "member_suffix": member,
    }


def test_cluster_grouping_keeps_twins_with_conflicting_member_suffixes_apart() -> None:
    records = [
        _record("r1", "p1", "ananya", "1111"),
        _record("r2", "p2", "ananyai", "2222"),
    ]

    result = group_candidates(records, ((0, 1),), [0.99], auto_threshold=0.5)

    assert result.assignments[0] != result.assignments[1]
    assert result.review_cases
    assert result.review_cases[0]["queue_reason"] == "lookalike_hard_conflict"


def test_cluster_metrics_use_pair_counts_and_b3() -> None:
    truth = {"a": "p1", "b": "p1", "c": "p2"}
    predicted = {"a": "g1", "b": "g1", "c": "g1"}

    metrics = cluster_metrics(truth, predicted)

    assert metrics["pairwise_precision"] == pytest.approx(1 / 3)
    assert metrics["pairwise_recall"] == pytest.approx(1.0)
    assert metrics["b3_precision"] == pytest.approx(5 / 9)
    assert metrics["b3_recall"] == pytest.approx(1.0)
    assert metrics["impure_predicted_clusters"] == 1
