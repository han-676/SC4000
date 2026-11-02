#!/usr/bin/env python3
"""Evaluate simple tile validation baselines without reading test labels.

Uses raw NPZ files directly and requires only NumPy. Results distinguish
graphs identical to a training graph from graphs with no training twin.
Raw-runtime and normalized-runtime diagnostics are reported separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def graph_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as graph:
        for key in ("node_opcode", "edge_index", "node_feat"):
            value = np.ascontiguousarray(graph[key])
            digest.update(key.encode())
            digest.update(str(value.shape).encode())
            digest.update(value.dtype.str.encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def score(runtime: np.ndarray, selected: np.ndarray) -> float:
    return float(2.0 - runtime[selected].min() / runtime.min())


def run(root: Path, output: Path, seed: int, repeats: int) -> dict:
    start = time.time()
    train = sorted((root / "tile" / "xla" / "train").glob("*.npz"))
    valid = sorted((root / "tile" / "xla" / "valid").glob("*.npz"))
    if not train or not valid:
        raise ValueError(f"missing tile train/valid files under {root}")
    train_hashes: set[str] = set()
    for index, path in enumerate(train, 1):
        train_hashes.add(graph_hash(path))
        if index % 1000 == 0 or index == len(train):
            print(f"hashed training graphs: {index}/{len(train)}", flush=True)

    rows = []
    for index, path in enumerate(valid, 1):
        signature = graph_hash(path)
        with np.load(path, allow_pickle=False) as graph:
            raw = graph["config_runtime"].astype(np.float64)
            normalizers = graph["config_runtime_normalizers"].astype(np.float64)
            configs = graph["config_feat"]
        if raw.ndim != 1 or normalizers.shape != raw.shape or len(configs) != len(raw):
            raise ValueError(f"inconsistent candidate arrays: {path}")
        if not len(raw) or not np.all(np.isfinite(raw) & (raw > 0)):
            raise ValueError(f"nonpositive/nonfinite validation runtimes: {path}")
        if not np.all(np.isfinite(normalizers) & (normalizers > 0)):
            raise ValueError(f"invalid runtime normalizers: {path}")

        # Stable per-graph seed, independent of file enumeration order.
        graph_seed = int(hashlib.sha256(path.stem.encode()).hexdigest()[:16], 16)
        rng = np.random.default_rng([seed, graph_seed])
        k = min(5, len(raw))
        selections = [rng.choice(len(raw), k, replace=False) for _ in range(repeats)]
        row = {
            "graph": path.stem,
            "graph_sha256": signature,
            "has_train_twin": signature in train_hashes,
            "n_configs": len(raw),
            "normalizer_min": float(normalizers.min()),
            "normalizer_max": float(normalizers.max()),
        }
        for target, runtime in (("raw", raw), ("normalized", raw / normalizers)):
            row[f"{target}_index_score"] = score(runtime, np.arange(k))
            row[f"{target}_random_score"] = float(np.mean([score(runtime, s) for s in selections]))
        rows.append(row)
        if index % 100 == 0 or index == len(valid):
            print(f"evaluated validation graphs: {index}/{len(valid)}", flush=True)

    groups = {}
    for name, subset in (
        ("all", rows),
        ("no_train_twin", [row for row in rows if not row["has_train_twin"]]),
        ("train_twin", [row for row in rows if row["has_train_twin"]]),
    ):
        groups[name] = {"n_graphs": len(subset)}
        for target in ("raw", "normalized"):
            for method in ("index", "random"):
                field = f"{target}_{method}_score"
                value = float(np.mean([row[field] for row in subset])) if subset else None
                groups[name][field] = value
                if value is not None:
                    groups[name][field.replace("_score", "_slowdown")] = 1.0 - value

    summary = {
        "collection": "tile:xla",
        "npz_root": str(root),
        "training_graph_count": len(train),
        "unique_training_graph_hashes": len(train_hashes),
        "seed": seed,
        "random_repeats_per_graph": repeats,
        "metric": "2 - min(runtime[selected_top5]) / min(runtime)",
        "metric_status": "diagnostic; confirm competition normalization convention before final reporting",
        "groups": groups,
        "elapsed_minutes": (time.time() - start) / 60,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "tile_validation_graphs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "tile_diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-repeats", type=int, default=20)
    args = parser.parse_args()
    if args.random_repeats < 1:
        parser.error("--random-repeats must be positive")
    run(args.npz_root.expanduser().resolve(), args.output_dir.expanduser().resolve(), args.seed, args.random_repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
