#!/usr/bin/env python3
"""Summarize TGraph cross-validation logs at graph level.

The training scripts print one final held-out Kendall tau per graph after each
fold.  This utility collects those values, writes durable CSV/JSON artifacts,
and reports both fold-level and graph-level summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path


FOLD_RE = re.compile(r"stage train fold (?P<fold>\d+)")
VALIDATE_RE = re.compile(r"fold(?P<fold>\d+): train \d+ graphs \| validate (?P<count>\d+) graphs")
FINAL_RE = re.compile(
    r"fold(?P<fold>\d+) best epoch (?P<epoch>\d+) \| FINAL val tau "
    r"(?:\([^\n)]*\) )?"
    r"(?P<tau>[+-]?\d+(?:\.\d+)?) 95% interval "
    r"(?P<low>[+-]?\d+(?:\.\d+)?)\.\.(?P<high>[+-]?\d+(?:\.\d+)?)"
)
GRAPH_RE = re.compile(r"^\s*(?P<graph>\S+)\s+(?P<tau>[+-]?\d+(?:\.\d+)?)\s*$")


@dataclass(frozen=True)
class FoldResult:
    fold: int
    best_epoch: int
    validate_graphs: int
    final_tau: float
    ci_low: float
    ci_high: float
    log: str


@dataclass(frozen=True)
class GraphResult:
    fold: int
    graph: str
    tau: float


def parse_log(path: Path) -> tuple[FoldResult, list[GraphResult]] | None:
    text = path.read_text(errors="replace")
    final_matches = list(FINAL_RE.finditer(text))
    if not final_matches:
        return None

    final = final_matches[-1]
    fold = int(final.group("fold"))
    validate_counts = {
        int(match.group("fold")): int(match.group("count"))
        for match in VALIDATE_RE.finditer(text)
    }

    graphs: list[GraphResult] = []
    for line in text[final.end() :].splitlines():
        if line.startswith("folds finished:") or line.startswith("exit code"):
            break
        match = GRAPH_RE.match(line)
        if match:
            graphs.append(
                GraphResult(fold=fold, graph=match.group("graph"), tau=float(match.group("tau")))
            )

    validate_graphs = validate_counts.get(fold, len(graphs))
    result = FoldResult(
        fold=fold,
        best_epoch=int(final.group("epoch")),
        validate_graphs=validate_graphs,
        final_tau=float(final.group("tau")),
        ci_low=float(final.group("low")),
        ci_high=float(final.group("high")),
        log=str(path),
    )
    return result, graphs


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("collection_dir", type=Path, help="Directory containing logs/ and out/")
    parser.add_argument("--label", help="Collection label used in generated artifacts")
    parser.add_argument("--output-dir", type=Path, help="Defaults to COLLECTION_DIR/out/analysis")
    args = parser.parse_args()

    root = args.collection_dir.expanduser().resolve()
    logs_dir = root / "logs"
    output_dir = args.output_dir or root / "out" / "analysis"
    label = args.label or root.name

    if not logs_dir.is_dir():
        parser.error(f"logs directory does not exist: {logs_dir}")

    # If a fold was rerun, retain the most recently modified completed log.
    selected: dict[int, tuple[float, FoldResult, list[GraphResult]]] = {}
    for path in sorted(logs_dir.glob("*_fold_*.out")):
        parsed = parse_log(path)
        if parsed is None:
            continue
        fold, graphs = parsed
        candidate = (path.stat().st_mtime, fold, graphs)
        previous = selected.get(fold.fold)
        if previous is None or candidate[0] > previous[0]:
            selected[fold.fold] = candidate

    if not selected:
        parser.error(f"no completed fold logs found in {logs_dir}")

    folds = [selected[index][1] for index in sorted(selected)]
    graph_results = [graph for index in sorted(selected) for graph in selected[index][2]]
    output_dir.mkdir(parents=True, exist_ok=True)

    fold_rows = [{"collection": label, **asdict(fold)} for fold in folds]
    write_csv(
        output_dir / "cv_fold_summary.csv",
        ["collection", "fold", "best_epoch", "validate_graphs", "final_tau", "ci_low", "ci_high", "log"],
        fold_rows,
    )

    ranked_graphs = sorted(graph_results, key=lambda item: item.tau)
    graph_rows = [
        {"collection": label, "rank_weakest_first": rank, **asdict(graph)}
        for rank, graph in enumerate(ranked_graphs, start=1)
    ]
    write_csv(
        output_dir / "cv_graph_scores.csv",
        ["collection", "rank_weakest_first", "fold", "graph", "tau"],
        graph_rows,
    )

    fold_taus = [fold.final_tau for fold in folds]
    total_graphs = sum(fold.validate_graphs for fold in folds)
    weighted_fold_tau = (
        sum(fold.final_tau * fold.validate_graphs for fold in folds) / total_graphs
        if total_graphs
        else math.nan
    )
    graph_taus = [graph.tau for graph in graph_results]
    summary = {
        "collection": label,
        "completed_folds": [fold.fold for fold in folds],
        "fold_count": len(folds),
        "held_out_graph_count": total_graphs,
        "parsed_graph_score_count": len(graph_results),
        "graph_scores_complete": len(graph_results) == total_graphs,
        "unweighted_fold_mean_tau": mean(fold_taus),
        "graph_count_weighted_fold_mean_tau": weighted_fold_tau,
        "direct_graph_mean_tau": mean(graph_taus),
        "graph_median_tau": statistics.median(graph_taus) if graph_taus else math.nan,
        "graph_population_std_tau": statistics.pstdev(graph_taus) if graph_taus else math.nan,
        "nonpositive_graph_count": sum(value <= 0 for value in graph_taus),
        "minimum_graph_tau": min(graph_taus, default=math.nan),
        "maximum_graph_tau": max(graph_taus, default=math.nan),
    }
    (output_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"Collection: {label}")
    print("fold  graphs  best_epoch  final_tau  95% interval")
    for fold in folds:
        print(
            f"{fold.fold:>4}  {fold.validate_graphs:>6}  {fold.best_epoch:>10}  "
            f"{fold.final_tau:+.4f}  [{fold.ci_low:+.3f}, {fold.ci_high:+.3f}]"
        )
    print(f"Unweighted fold mean:          {summary['unweighted_fold_mean_tau']:+.4f}")
    print(f"Graph-count-weighted fold mean:{summary['graph_count_weighted_fold_mean_tau']:+.4f}")
    if len(graph_results) != total_graphs:
        print(
            "Warning: parsed "
            f"{len(graph_results)}/{total_graphs} per-graph scores; direct graph statistics are incomplete."
        )
    if graph_results:
        print(f"Direct mean over graph scores: {summary['direct_graph_mean_tau']:+.4f}")
        print(f"Non-positive graph scores:     {summary['nonpositive_graph_count']}/{len(graph_results)}")
        print("Weakest held-out graphs:")
        for graph in ranked_graphs[:10]:
            print(f"  fold {graph.fold}: {graph.graph:<45} {graph.tau:+.4f}")
    else:
        print("Warning: per-graph score lines were not found in the completed logs.")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
