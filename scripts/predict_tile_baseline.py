#!/usr/bin/env python3
"""Generate tile component predictions from the saved MLP; never load test runtimes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from train_tile_baseline import TileMLP, predict, signed_log


def read_test_features(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as graph:
        nodes = signed_log(graph["node_feat"])
        opcode = graph["node_opcode"].astype(np.int64)
        if not len(opcode) or np.any(opcode < 0) or np.any(opcode >= 128):
            raise ValueError(f"unexpected opcode array: {path}")
        hist = np.bincount(opcode, minlength=128).astype(np.float32) / len(opcode)
        pooled = np.concatenate([
            nodes.mean(0), nodes.max(0), hist,
            np.log1p([len(nodes), len(graph["edge_index"])]).astype(np.float32),
        ])
        configs = signed_log(graph["config_feat"])
    if len(configs) == 0:
        raise ValueError(f"no configurations: {path}")
    return dict(name=path.stem, pooled=pooled, cfg=configs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be empty or new")
    files = sorted((args.npz_root / "tile" / "xla" / "test").glob("*.npz"))
    if not files:
        parser.error("tile test files not found")
    with args.sample_submission.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if fieldnames != ["ID", "TopConfigs"] or len({row['ID'] for row in rows}) != len(rows):
        raise ValueError("unexpected sample-submission schema or duplicate IDs")
    expected = {row["ID"] for row in rows if row["ID"].startswith("tile:xla:")}
    actual = {f"tile:xla:{path.stem}" for path in files}
    if expected != actual:
        raise ValueError(f"tile IDs differ: missing={len(expected-actual)}, extra={len(actual-expected)}")

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    stats = checkpoint["stats"]
    model = TileMLP(len(stats["graph_mean"]), len(stats["cfg_mean"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    predictions = {}
    short_graphs = []
    for index, path in enumerate(files, 1):
        graph = read_test_features(path)
        scores = predict(model, graph, stats, device)
        if not np.isfinite(scores).all():
            raise ValueError(f"nonfinite predicted scores: {path}")
        k = min(5, len(scores))
        top = np.argsort(scores, kind="stable")[:k]
        assert len(set(top.tolist())) == k and np.all((top >= 0) & (top < len(scores)))
        if k < 5:
            short_graphs.append(dict(graph=path.stem, n_configs=len(scores)))
        predictions[f"tile:xla:{path.stem}"] = ";".join(map(str, top))
        if index % 100 == 0 or index == len(files):
            print(f"predicted test graphs: {index}/{len(files)}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with (output / "pred_tile_xla_mlp.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({"ID": key, "TopConfigs": value} for key, value in predictions.items())
    for row in rows:
        if row["ID"] in predictions:
            row["TopConfigs"] = predictions[row["ID"]]
    with (output / "submission_tile_mlp.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        collection="tile:xla", model="pooled_graph_config_mlp",
        checkpoint=str(args.checkpoint), checkpoint_epoch=checkpoint["epoch"],
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        component_rows=len(predictions), submission_rows=len(rows),
        unchanged_sample_rows=len(rows)-len(predictions),
        graphs_with_fewer_than_five_configs=short_graphs,
        test_runtime_labels_read=False, device=str(device),
        elapsed_minutes=(time.time()-started)/60,
    )
    (output / "prediction_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print("TILE PREDICT DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
