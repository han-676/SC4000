"""Audit all tile results and reproduce the published kernel bootstrap without training code.

Requires NumPy. Run from any directory; outputs go to report/analysis/tile/.
"""
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {
    "full": "tile",
    "T1": "tile_ablations/a1_no_message_passing",
    "T2": "tile_ablations/a2_late_join",
    "T3": "tile_ablations/a3_mse_loss",
    "T4": "tile_ablations/a4_no_node_features",
    "T5": "tile_ablations/a5_undirected",
    "baseline": "tile_ablations/baseline_minimal",
}
METRICS = ("top5", "top5_notwin", "tau", "tau_notwin")


def main():
    result = {}
    by_kernel = {}
    expected_graphs = None
    expected_twins = None
    for label, variant in VARIANTS.items():
        folder = ROOT / "out" / variant
        seeds = []
        kernel_seeds = []
        graph_set = None
        for seed in range(3):
            done = json.loads((folder / f"done_seed{seed}.json").read_text())
            assert done["seed"] == seed
            with (folder / f"valid_seed{seed}.csv").open() as f:
                kernels = list(csv.DictReader(f))
            assert len(kernels) == 676
            graphs = {r["graph"] for r in kernels}
            assert len(graphs) == 676
            if graph_set is not None:
                assert graphs == graph_set
            graph_set = graphs
            if expected_graphs is None:
                expected_graphs = graphs
            assert graphs == expected_graphs
            twin_map = {r["graph"]: r["has_twin"].lower() == "true" for r in kernels}
            if expected_twins is None:
                expected_twins = twin_map
            assert twin_map == expected_twins
            no_twin = [r for r in kernels if r["has_twin"].lower() == "false"]
            assert len(no_twin) == 544
            kernel_seeds.append({r["graph"]: r for r in kernels})
            for metric in METRICS:
                selected = no_twin if metric.endswith("_notwin") else kernels
                column = metric.removesuffix("_notwin")
                mean = statistics.mean(float(r[column]) for r in selected)
                assert math.isclose(mean, done["valid"][metric], abs_tol=1e-10)
            with (folder / f"history_seed{seed}.csv").open() as f:
                history = list(csv.DictReader(f))
            selected = max(history, key=lambda r: float(r["top5_notwin"]))
            assert int(selected["epoch"]) == done["best_epoch"]
            late = [r for r in history if 82 <= int(r["epoch"]) <= 100]
            assert [int(r["epoch"]) for r in late] == list(range(82, 101, 2))
            seeds.append({"seed": seed, "best_epoch": done["best_epoch"], **done["valid"],
                          "late_tau": statistics.mean(float(r["tau"]) for r in late)})
        result[label] = {
            "variant": variant, "seeds": seeds,
            "summary": {metric: {"mean": statistics.mean(r[metric] for r in seeds),
                                  "sample_sd": statistics.stdev(r[metric] for r in seeds)}
                        for metric in (*METRICS, "late_tau")},
        }
        by_kernel[label] = {
            graph: {metric: statistics.mean(float(seed[graph][metric]) for seed in kernel_seeds)
                    for metric in ("top5", "tau")}
            for graph in sorted(graph_set)
        }
    # Match summary.py: one RNG stream across variants, and its original metric order.
    rng = np.random.default_rng(0)
    with (ROOT / "out/tile_ablations/summary.csv").open() as f:
        published = list(csv.DictReader(f))
    summary_rows = []
    for i, (label, record) in enumerate(result.items()):
        upstream = published[i]
        for metric in METRICS:
            for suffix, key in (("mean", "mean"), ("std", "sample_sd")):
                assert math.isclose(record["summary"][metric][key],
                                    float(upstream[f"{metric}_{suffix}"]), abs_tol=1e-10)
        if label == "full":
            continue
        row = {"variant": label}
        for metric in METRICS:
            column = metric.removesuffix("_notwin")
            graphs = [g for g in by_kernel[label]
                      if not metric.endswith("_notwin") or not expected_twins[g]]
            delta = np.array([by_kernel[label][g][column] - by_kernel["full"][g][column]
                              for g in graphs])
            boot = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            for key, value in ((f"d_{metric}", float(delta.mean())),
                               (f"d_{metric}_lo", float(lo)), (f"d_{metric}_hi", float(hi))):
                assert math.isclose(value, float(upstream[key]), abs_tol=1e-10), (label, key)
                row[key] = value
            seed_delta = [a[metric] - b[metric] for a, b in zip(record["seeds"], result["full"]["seeds"])]
            row[f"d_{metric}_seed_sd"] = statistics.stdev(seed_delta)
            row[f"d_{metric}_seed_min"] = min(seed_delta)
            row[f"d_{metric}_seed_max"] = max(seed_delta)
        row["d_late_tau"] = record["summary"]["late_tau"]["mean"] - result["full"]["summary"]["late_tau"]["mean"]
        summary_rows.append(row)
    output = ROOT / "report/analysis/tile"
    output.mkdir(parents=True, exist_ok=True)
    (output / "available_evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "paired_summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print("Verified all 21 tile runs, matching kernels/twin flags, chosen-checkpoint metrics,")
    print("selection criterion, three-seed summaries and all published paired bootstrap intervals.")
    print("Computed paired seed-delta spread and the post-hoc late-window tau deltas.")


if __name__ == "__main__":
    main()
