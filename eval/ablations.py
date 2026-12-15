"""Run development-only ablations and review-workload sweeps."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from app.matching.blocking import generate_candidates
from app.matching.cluster import group_candidates
from app.matching.features import feature_rows
from app.matching.model import load_pair_model
from app.matching.normalize import normalize_record
from app.matching.rules import rule_scores
from eval.cluster_metrics import cluster_metrics


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _connected_components(
    records: list[dict[str, Any]],
    pairs: tuple[tuple[int, int], ...],
    accepted_mask: list[bool],
) -> dict[str, str]:
    parents = list(range(len(records)))

    def find(item: int) -> int:
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    for (left, right), accept in zip(pairs, accepted_mask):
        if not accept:
            continue
        rl, rr = find(left), find(right)
        if rl != rr:
            new_root, old_root = sorted((rl, rr))
            parents[old_root] = new_root

    groups: dict[int, list[str]] = {}
    for index, record in enumerate(records):
        groups.setdefault(find(index), []).append(str(record["record_id"]))
    canonical_by_root = {root: f"entity_{min(ids)}" for root, ids in groups.items()}
    return {
        str(record["record_id"]): canonical_by_root[find(index)]
        for index, record in enumerate(records)
    }


def _assignment_map(records: list[dict[str, Any]], assignments: list[str]) -> dict[str, str]:
    return {
        str(record["record_id"]): entity_id
        for record, entity_id in zip(records, assignments)
    }


def _total_true_pairs(truth: dict[str, str]) -> int:
    counts: dict[str, int] = {}
    for entity_id in truth.values():
        counts[entity_id] = counts.get(entity_id, 0) + 1
    return sum(size * (size - 1) // 2 for size in counts.values())


def _candidate_recall(
    records: list[dict[str, Any]],
    pairs: tuple[tuple[int, int], ...],
    truth: dict[str, str],
    total_true: int,
) -> float:
    if total_true == 0:
        return 1.0
    hits = sum(
        1
        for left, right in pairs
        if truth[records[left]["record_id"]] == truth[records[right]["record_id"]]
    )
    return hits / total_true


def _summarize_cluster(
    truth: dict[str, str],
    predicted: dict[str, str],
    candidate_pairs: int,
    candidate_recall: float,
    review_cases: int,
    runtime_seconds: float,
) -> dict[str, Any]:
    metrics = cluster_metrics(truth, predicted)
    false_merges = int(metrics["predicted_positive_pairs"]) - int(metrics["true_positive_pairs"])
    return {
        "candidate_pairs": candidate_pairs,
        "candidate_recall": round(candidate_recall, 6),
        "review_cases": review_cases,
        "runtime_seconds": round(runtime_seconds, 4),
        "false_merge_pairs": false_merges,
        **metrics,
    }


def run_dev_ablations(
    records_path: Path,
    truth_path: Path,
    model_path: Path,
    metadata_path: Path,
) -> dict[str, Any]:
    raw_records = _read_rows(records_path)
    truth = {row["record_id"]: row["entity_id"] for row in _read_rows(truth_path)}
    total_true = _total_true_pairs(truth)
    model = load_pair_model(model_path)

    rules_threshold = 0.40
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        rules_meta = meta.get("development_metrics", {}).get("development", {}).get("rules_baseline", {})
        rules_threshold = float(
            rules_meta.get("selected_threshold_from_oof", rules_meta.get("selected_threshold", 0.40))
        )

    t0 = time.perf_counter()
    normalized = [
        {
            **record,
            **normalize_record(record),
            "record_id": record["record_id"],
            "source_system": record["source_system"],
        }
        for record in raw_records
    ]
    norm_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    blocking_all = generate_candidates(normalized)
    block_time = time.perf_counter() - t1
    cand_recall_all = _candidate_recall(normalized, blocking_all.pairs, truth, total_true)

    t2 = time.perf_counter()
    features_all = feature_rows(normalized, blocking_all.pairs)
    probs_all = model.predict_proba(features_all).tolist()
    score_time = time.perf_counter() - t2

    ablations: dict[str, Any] = {}

    t_exact = time.perf_counter()
    exact_mask = [
        bool(
            (feat["dob_exact"] and feat["phone_exact"])
            or (
                feat["dob_exact"]
                and feat["given_exact"]
                and feat["family_exact"]
                and feat["member_suffix_agree"]
            )
        )
        for feat in features_all
    ]
    exact_pred = _connected_components(normalized, blocking_all.pairs, exact_mask)
    ablations["exact_id_baseline"] = _summarize_cluster(
        truth,
        exact_pred,
        len(blocking_all.pairs),
        cand_recall_all,
        0,
        norm_time + block_time + (time.perf_counter() - t_exact),
    )

    t_rules = time.perf_counter()
    r_scores = rule_scores(normalized, blocking_all.pairs)
    rules_cc = _connected_components(
        normalized, blocking_all.pairs, [score >= rules_threshold for score in r_scores]
    )
    ablations["rules_baseline_connected_components"] = _summarize_cluster(
        truth,
        rules_cc,
        len(blocking_all.pairs),
        cand_recall_all,
        0,
        norm_time + block_time + (time.perf_counter() - t_rules),
    )
    t_rg = time.perf_counter()
    rules_guarded = group_candidates(
        normalized, blocking_all.pairs, r_scores, auto_threshold=rules_threshold
    )
    ablations["rules_baseline_guarded"] = _summarize_cluster(
        truth,
        _assignment_map(normalized, rules_guarded.assignments),
        len(blocking_all.pairs),
        cand_recall_all,
        len(rules_guarded.review_cases),
        norm_time + block_time + (time.perf_counter() - t_rg),
    )

    for pass_name in ("phone_birth_year", "family_birth_year"):
        tp = time.perf_counter()
        single_block = generate_candidates(normalized, rules=(pass_name,))
        single_feats = feature_rows(normalized, single_block.pairs)
        single_probs = model.predict_proba(single_feats).tolist()
        single_group = group_candidates(
            normalized, single_block.pairs, single_probs, auto_threshold=model.threshold
        )
        ablations[f"single_pass_{pass_name}_hgb"] = _summarize_cluster(
            truth,
            _assignment_map(normalized, single_group.assignments),
            len(single_block.pairs),
            _candidate_recall(normalized, single_block.pairs, truth, total_true),
            len(single_group.review_cases),
            norm_time + (time.perf_counter() - tp),
        )

    t_cc = time.perf_counter()
    hgb_cc = _connected_components(
        normalized, blocking_all.pairs, [p >= model.threshold for p in probs_all]
    )
    ablations["hgb_connected_components"] = _summarize_cluster(
        truth,
        hgb_cc,
        len(blocking_all.pairs),
        cand_recall_all,
        0,
        norm_time + block_time + score_time + (time.perf_counter() - t_cc),
    )

    t_gg = time.perf_counter()
    hgb_guarded = group_candidates(
        normalized, blocking_all.pairs, probs_all, auto_threshold=model.threshold
    )
    ablations["hgb_guarded_clustering"] = _summarize_cluster(
        truth,
        _assignment_map(normalized, hgb_guarded.assignments),
        len(blocking_all.pairs),
        cand_recall_all,
        len(hgb_guarded.review_cases),
        norm_time + block_time + score_time + (time.perf_counter() - t_gg),
    )

    thresholds = sorted(
        {0.50, 0.60, 0.70, 0.75, 0.80, 0.85, round(float(model.threshold), 2), 0.90, 0.95}
    )
    workload_curve: list[dict[str, Any]] = []
    for auto_t in thresholds:
        review_t = round(min(0.45, auto_t * 0.5), 4)
        grouped = group_candidates(
            normalized,
            blocking_all.pairs,
            probs_all,
            auto_threshold=auto_t,
            review_threshold=review_t,
        )
        cm = cluster_metrics(truth, _assignment_map(normalized, grouped.assignments))
        false_merges = int(cm["predicted_positive_pairs"]) - int(cm["true_positive_pairs"])
        workload_curve.append(
            {
                "auto_threshold": auto_t,
                "review_threshold": review_t,
                "review_queue_size": len(grouped.review_cases),
                "review_queue_pct_candidates": round(
                    len(grouped.review_cases) / len(blocking_all.pairs), 4
                )
                if blocking_all.pairs
                else 0.0,
                "pairwise_precision": round(float(cm["pairwise_precision"]), 6),
                "pairwise_recall": round(float(cm["pairwise_recall"]), 6),
                "pairwise_f1": round(float(cm["pairwise_f1"]), 6),
                "b3_f1": round(float(cm["b3_f1"]), 6),
                "false_merge_pairs": false_merges,
                "impure_predicted_clusters": int(cm["impure_predicted_clusters"]),
            }
        )

    return {
        "split": "dev",
        "records": len(raw_records),
        "total_true_pairs": total_true,
        "model_threshold": model.threshold,
        "rules_threshold": rules_threshold,
        "ablations": ablations,
        "workload_vs_f1_curve": workload_curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("data/splits/dev_records.csv"))
    parser.add_argument("--truth", type=Path, default=Path("data/ground_truth/dev_truth.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/pair_model.joblib"))
    parser.add_argument("--metadata", type=Path, default=Path("models/metadata.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/dev_ablations.json"))
    args = parser.parse_args()
    report = run_dev_ablations(args.records, args.truth, args.model, args.metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
