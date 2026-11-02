#!/usr/bin/env python3
"""Train a pooled-graph/configuration MLP on tile train; select on valid.

Requires NumPy and PyTorch. Candidate indices and test labels are never input
features. Raw and normalized-runtime validation scores are both reported while
the official normalization convention is being verified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tile_diagnostics import graph_hash, score


def signed_log(x):
    x = np.asarray(x, dtype=np.float32)
    return np.sign(x) * np.log1p(np.abs(x))


def read_graph(path):
    with np.load(path, allow_pickle=False) as z:
        nodes = signed_log(z["node_feat"])
        opcode = z["node_opcode"].astype(np.int64)
        if np.any(opcode < 0) or np.any(opcode >= 128):
            raise ValueError(f"unexpected opcode: {path}")
        hist = np.bincount(opcode, minlength=128).astype(np.float32) / len(opcode)
        pooled = np.concatenate([
            nodes.mean(0), nodes.max(0), hist,
            np.log1p([len(nodes), len(z["edge_index"])]).astype(np.float32),
        ])
        cfg = signed_log(z["config_feat"])
        raw = z["config_runtime"].astype(np.float64)
        normalizer = z["config_runtime_normalizers"].astype(np.float64)
    if len(raw) != len(cfg) or raw.shape != normalizer.shape:
        raise ValueError(f"mismatched candidates: {path}")
    if not np.all(np.isfinite(raw) & (raw > 0) & np.isfinite(normalizer) & (normalizer > 0)):
        raise ValueError(f"invalid train/valid runtimes: {path}")
    normalized = raw / normalizer
    target = (np.log(normalized) - np.median(np.log(normalized))).astype(np.float32)
    return dict(name=path.stem, pooled=pooled, cfg=cfg, raw=raw,
                normalized=normalized, target=target, signature=graph_hash(path))


class TileMLP(nn.Module):
    def __init__(self, graph_dim, config_dim):
        super().__init__()
        self.graph = nn.Sequential(nn.Linear(graph_dim, 128), nn.GELU())
        self.config = nn.Sequential(nn.Linear(config_dim, 128), nn.GELU())
        self.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, graph, configs):
        return self.head(torch.cat([self.graph(graph), self.config(configs)], -1)).squeeze(-1)


def tensors(graph, rows, stats, device):
    cfg = (graph["cfg"][rows] - stats["cfg_mean"]) / stats["cfg_std"]
    pooled = (graph["pooled"] - stats["graph_mean"]) / stats["graph_std"]
    return (
        torch.as_tensor(np.broadcast_to(pooled, (len(rows), len(pooled))).copy(), device=device),
        torch.as_tensor(cfg, device=device),
    )


@torch.no_grad()
def predict(model, graph, stats, device, rows=None):
    if rows is None:
        rows = np.arange(len(graph["cfg"]))
    return np.concatenate([
        model(*tensors(graph, part, stats, device)).cpu().numpy()
        for part in (rows[i:i + 4096] for i in range(0, len(rows), 4096))
    ])


@torch.no_grad()
def evaluate(model, valid, stats, device, train_hashes):
    model.eval()
    rows = []
    for graph in valid:
        prediction = predict(model, graph, stats, device)
        selected = np.argsort(prediction, kind="stable")[:5]
        rows.append(dict(
            graph=graph["name"], has_train_twin=graph["signature"] in train_hashes,
            raw_score=score(graph["raw"], selected),
            normalized_score=score(graph["normalized"], selected),
            selected_configs=";".join(map(str, selected)),
        ))
    summary = {}
    for name, subset in (("all", rows),
                         ("no_train_twin", [r for r in rows if not r["has_train_twin"]]),
                         ("train_twin", [r for r in rows if r["has_train_twin"]])):
        summary[name] = dict(n_graphs=len(subset))
        for key in ("raw_score", "normalized_score"):
            summary[name][key] = float(np.mean([r[key] for r in subset])) if subset else None
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graphs-per-step", type=int, default=32)
    parser.add_argument("--configs-per-graph", type=int, default=64)
    parser.add_argument("--smoke", action="store_true", help="Use 32 train and 8 valid graphs, one epoch")
    args = parser.parse_args()
    if min(args.epochs, args.eval_every, args.graphs_per_step, args.configs_per_graph) < 1:
        parser.error("epoch and batch settings must be positive")
    output = args.output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output directory must be empty or new; choose a fresh run directory")
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} | torch {torch.__version__} | smoke {args.smoke}", flush=True)
    files = {split: sorted((args.npz_root / "tile" / "xla" / split).glob("*.npz"))
             for split in ("train", "valid")}
    if not files["train"] or not files["valid"]:
        parser.error("missing tile train/valid data")
    if args.smoke:
        files = dict(train=files["train"][:32], valid=files["valid"][:8])
        args.epochs = 1
    data = {}
    for split, paths in files.items():
        data[split] = []
        for i, path in enumerate(paths, 1):
            data[split].append(read_graph(path))
            if i % 1000 == 0 or i == len(paths):
                print(f"loaded {split}: {i}/{len(paths)}", flush=True)
    train, valid = data["train"], data["valid"]
    graph_features = np.stack([g["pooled"] for g in train])
    # Train-only config statistics with equal graph sampling weights.
    samples = []
    rng = np.random.default_rng(args.seed)
    for graph in train:
        rows = rng.choice(len(graph["cfg"]), min(64, len(graph["cfg"])), replace=False)
        samples.append(graph["cfg"][rows])
    config_features = np.concatenate(samples)
    stats = dict(graph_mean=graph_features.mean(0), graph_std=np.maximum(graph_features.std(0), 1e-5),
                 cfg_mean=config_features.mean(0), cfg_std=np.maximum(config_features.std(0), 1e-5))
    del graph_features, config_features, samples
    model = TileMLP(len(stats["graph_mean"]), len(stats["cfg_mean"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    train_hashes = {g["signature"] for g in train}
    best = -float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        tick = time.time()
        model.train()
        rng = np.random.default_rng([args.seed, epoch])
        order = rng.permutation(len(train))
        losses = []
        for start in range(0, len(order), args.graphs_per_step):
            graph_tensors, config_tensors, targets, weights = [], [], [], []
            batch = order[start:start + args.graphs_per_step]
            for index in batch:
                graph = train[index]
                selected = rng.choice(len(graph["cfg"]), min(args.configs_per_graph, len(graph["cfg"])), replace=False)
                gt, ct = tensors(graph, selected, stats, device)
                graph_tensors.append(gt)
                config_tensors.append(ct)
                targets.append(torch.as_tensor(graph["target"][selected], device=device))
                weights.append(torch.full((len(selected),), 1 / (len(selected) * len(batch)), device=device))
            prediction = model(torch.cat(graph_tensors), torch.cat(config_tensors))
            loss = (F.smooth_l1_loss(prediction, torch.cat(targets), reduction="none") * torch.cat(weights)).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        print(f"epoch {epoch}: loss {np.mean(losses):.5f}, train seconds {time.time()-tick:.1f}", flush=True)
        if epoch % args.eval_every != 0 and epoch != args.epochs:
            continue
        summary, rows = evaluate(model, valid, stats, device, train_hashes)
        # Smoke data may have no twin-free graphs; use all only in that case.
        selection = summary["no_train_twin"]["normalized_score"]
        if selection is None:
            selection = summary["all"]["normalized_score"]
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation=summary))
        print(f"validation epoch {epoch}: {json.dumps(summary)}", flush=True)
        if selection > best:
            best = selection
            torch.save(dict(model=model.state_dict(), stats=stats, epoch=epoch,
                            args=vars(args), validation=summary), output / "model_best.pt")
            with (output / "validation_graphs_best.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (output / "best_validation.json").write_text(json.dumps(dict(epoch=epoch, validation=summary), indent=2) + "\n")

    # Reload the selected weights before the candidate-permutation check.
    checkpoint = torch.load(output / "model_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    graph = valid[0]
    order = np.random.default_rng(123).permutation(len(graph["cfg"]))
    original = predict(model, graph, stats, device)
    permuted = predict(model, graph, stats, device, order)
    restored = np.empty_like(permuted)
    restored[order] = permuted
    np.testing.assert_allclose(original, restored, rtol=1e-4, atol=1e-5)
    metadata = dict(
        collection="tile:xla", model="pooled_graph_config_mlp", smoke=args.smoke,
        training_graphs=len(train), validation_graphs=len(valid), seed=args.seed,
        best_epoch=checkpoint["epoch"], validation=checkpoint["validation"],
        permutation_max_abs_difference=float(np.max(np.abs(original-restored))),
        elapsed_minutes=(time.time()-started)/60,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        metric_status="diagnostic; official normalization convention pending verification",
    )
    (output / "run_summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    print("TILE BASELINE DONE", flush=True)


if __name__ == "__main__":
    main()
