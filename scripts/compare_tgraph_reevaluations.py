#!/usr/bin/env python3
"""Compare two TGraph checkpoint reevaluations graph by graph."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path


def graph_scores(payload: dict[str, object]) -> dict[str, tuple[int, float]]:
    scores: dict[str, tuple[int, float]] = {}
    for fold in payload["folds"]:
        fold_id = int(fold["fold"])
        for graph, score in fold["per_graph"].items():
            if graph in scores:
                raise ValueError(f"duplicate graph in reevaluation: {graph}")
            scores[graph] = (fold_id, float(score))
    return scores


def load_results(path: Path, collection: str | None = None, eval_chunk: int | None = None) -> dict[str, object]:
    if path.is_file():
        return json.loads(path.read_text())
    if collection is None or eval_chunk is None:
        raise ValueError("fold directories require --collection and --directory-eval-chunk")
    folds = [json.loads(item.read_text()) for item in sorted(path.glob("done_fold*.json"))]
    if len(folds) != 5:
        raise ValueError(f"expected five completed fold files in {path}")
    scores = [float(score) for fold in folds for score in fold["per_graph"].values()]
    return {
        "collection": collection,
        "eval_chunk": eval_chunk,
        "folds": folds,
        "graph_mean_tau": statistics.fmean(scores),
    }


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def sign_test_pvalue(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--prefix", default="eval_chunk_64_vs_128")
    parser.add_argument("--collection", help="Required when loading a directory of fold JSON files")
    parser.add_argument("--directory-eval-chunk", type=int)
    args = parser.parse_args()

    baseline_payload = load_results(args.baseline, args.collection, args.directory_eval_chunk)
    candidate_payload = load_results(args.candidate, args.collection, args.directory_eval_chunk)
    if baseline_payload["collection"] != candidate_payload["collection"]:
        raise ValueError("collections differ")
    baseline = graph_scores(baseline_payload)
    candidate = graph_scores(candidate_payload)
    if baseline.keys() != candidate.keys():
        missing = sorted(baseline.keys() - candidate.keys())
        extra = sorted(candidate.keys() - baseline.keys())
        raise ValueError(f"graph sets differ; missing={missing}, extra={extra}")

    rows = []
    for graph in baseline:
        fold, before = baseline[graph]
        candidate_fold, after = candidate[graph]
        if fold != candidate_fold:
            raise ValueError(f"fold changed for {graph}: {fold} -> {candidate_fold}")
        rows.append(
            {
                "graph": graph,
                "fold": fold,
                "baseline_tau": before,
                "candidate_tau": after,
                "delta_tau": after - before,
            }
        )

    deltas = [row["delta_tau"] for row in rows]
    tolerance = 1e-12
    wins = sum(delta > tolerance for delta in deltas)
    losses = sum(delta < -tolerance for delta in deltas)
    ties = len(deltas) - wins - losses
    rng = random.Random(0)
    boot_means = [
        statistics.fmean(rng.choices(deltas, k=len(deltas)))
        for _ in range(args.bootstrap_samples)
    ]
    summary = {
        "collection": baseline_payload["collection"],
        "baseline_eval_chunk": baseline_payload["eval_chunk"],
        "candidate_eval_chunk": candidate_payload["eval_chunk"],
        "graph_count": len(rows),
        "baseline_graph_mean_tau": baseline_payload["graph_mean_tau"],
        "candidate_graph_mean_tau": candidate_payload["graph_mean_tau"],
        "mean_delta_tau": statistics.fmean(deltas),
        "median_delta_tau": statistics.median(deltas),
        "population_std_delta_tau": statistics.pstdev(deltas),
        "bootstrap_95_ci_mean_delta_tau": [
            percentile(boot_means, 0.025),
            percentile(boot_means, 0.975),
        ],
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "two_sided_sign_test_pvalue": sign_test_pvalue(wins, losses),
    }

    output_dir = args.output_dir or args.candidate.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / f"{args.prefix}_graph_deltas.csv"
    with detail_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["delta_tau"], reverse=True))
    summary_path = output_dir / f"{args.prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    print("Most improved graphs:")
    for row in sorted(rows, key=lambda row: row["delta_tau"], reverse=True)[:10]:
        print(f"  {row['graph']:<48} {row['delta_tau']:+.4f}")
    print("Most harmed graphs:")
    for row in sorted(rows, key=lambda row: row["delta_tau"])[:10]:
        print(f"  {row['graph']:<48} {row['delta_tau']:+.4f}")
    print(f"saved: {summary_path}")
    print(f"saved: {detail_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
