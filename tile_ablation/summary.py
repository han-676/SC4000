"""Ablation table for the tile:xla model (valid split, model-only ranking: no twin lookup, no default hedge).

    uv run tile_ablation/summary.py          # on your PC, after copying the returned run folders into out/tile_ablations/

Full model: out/tile/{done,valid}_seed*.{json,csv} (the 3 trained seeds).
Ablations / baseline: out/tile_ablations/<variant>/{done,valid}_seed*.{json,csv}, written by
`tile_train.py --stage train --name <variant>` (tile_ablation/train_job.sh).
Table 1: mean +- std over seeds of the valid top-5 score and Kendall tau, on all kernels and on kernels without an
identical train kernel (no-twin), as reported by tile_train.py for each seed's chosen checkpoint.
Table 2: difference to the full model per kernel (each side averaged over its seeds first), with a 95% bootstrap
interval over kernels. The interval covers which kernels are in valid, not seed-to-seed noise: compare it with the
seed std in table 1 too.
Writes out/tile_ablations/summary.md and summary.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tile_train import ABLATION_OUT, OUT, TileModel  # noqa: E402

FULL = "full model"
RUNS = [  # (label, folder, change from the full model)
    (FULL, OUT, "none (3 SAGE layers, early join, ListMLE, node features, directed messages)"),
    ("A1 no message passing", ABLATION_OUT / "a1_no_message_passing", "--layers 0"),
    ("A2 late join", ABLATION_OUT / "a2_late_join", "--join late"),
    ("A3 MSE loss", ABLATION_OUT / "a3_mse_loss", "--loss mse"),
    ("A4 no node features", ABLATION_OUT / "a4_no_node_features", "--no-node-feat"),
    ("A5 undirected messages", ABLATION_OUT / "a5_undirected", "--undirected"),
    ("baseline (all five)", ABLATION_OUT / "baseline_minimal",
     "--layers 0 --join late --loss mse --no-node-feat --undirected"),
]
METRICS = [("top5", "top-5"), ("top5_notwin", "top-5 no-twin"), ("tau", "tau"), ("tau_notwin", "tau no-twin")]
N_BOOT = 10_000


def load_run(folder):
    """Per-seed summary rows and per-kernel tables of every finished seed in `folder`."""
    seeds, kernels = [], []
    for done_p in sorted(folder.glob("done_seed*.json")):
        d = json.loads(done_p.read_text())
        seeds.append(dict(seed=d["seed"], best_epoch=d["best_epoch"], **d["valid"]))
        valid_p = folder / f"valid_seed{d['seed']}.csv"
        if valid_p.exists():
            kernels.append(pd.read_csv(valid_p).assign(seed=d["seed"]))
    return pd.DataFrame(seeds), (pd.concat(kernels) if kernels else None)


def n_params(folder):
    for p in sorted(folder.glob("model_seed*.pt")):
        model = TileModel(**torch.load(p, map_location="cpu", weights_only=False)["hparams"])
        return sum(t.numel() for t in model.parameters())
    return None


def per_kernel_mean(kernels):
    """Seed-averaged top5 / tau per kernel."""
    return kernels.groupby("graph").agg(has_twin=("has_twin", "first"), top5=("top5", "mean"), tau=("tau", "mean"))


def paired_diff(a, b, metric, notwin, rng):
    """Mean of a - b over common kernels and its 95% bootstrap interval."""
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    if notwin:
        keep = ~a.has_twin.astype(bool)
        a, b = a[keep], b[keep]
    d = (a[metric] - b[metric]).to_numpy()
    boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return d.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def md_table(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252 (no ± / Δ)
    rng = np.random.default_rng(0)
    rows, kernels_by_run = [], {}
    for label, folder, change in RUNS:
        seeds, kernels = load_run(folder)
        row = dict(model=label, change=change, seeds=len(seeds), params=n_params(folder))
        if len(seeds):
            row["best epochs"] = ",".join(str(e) for e in seeds.best_epoch)
            for m, _ in METRICS:
                row[f"{m}_mean"], row[f"{m}_std"] = seeds[m].mean(), seeds[m].std(ddof=1) if len(seeds) > 1 else 0.0
        if kernels is not None:
            kernels_by_run[label] = per_kernel_mean(kernels)
        rows.append(row)
    table = pd.DataFrame(rows)

    if FULL in kernels_by_run:
        full = kernels_by_run[FULL]
        for i, (label, _, _) in enumerate(RUNS):
            if label == FULL or label not in kernels_by_run:
                continue
            for m, notwin in (("top5", False), ("top5", True), ("tau", False), ("tau", True)):
                key = f"d_{m}{'_notwin' if notwin else ''}"
                table.loc[i, [key, key + "_lo", key + "_hi"]] = paired_diff(kernels_by_run[label], full, m, notwin, rng)

    def fmt(r, m):
        if not r["seeds"]:
            return "not run yet"
        return f"{r[m + '_mean']:.4f} ± {r[m + '_std']:.4f}" if r["seeds"] > 1 else f"{r[m + '_mean']:.4f}"

    t1 = pd.DataFrame([{"model": r["model"], "change": r["change"], "seeds": r["seeds"],
                        "params": f"{int(r['params']):,}" if pd.notna(r["params"]) else "",
                        **{name: fmt(r, m) for m, name in METRICS}} for _, r in table.iterrows()])
    diff_cols = {}
    for key, name in (("d_top5", "Δ top-5"), ("d_top5_notwin", "Δ top-5 no-twin"), ("d_tau", "Δ tau"),
                      ("d_tau_notwin", "Δ tau no-twin")):
        if key in table:
            diff_cols[name] = [f"{r[key]:+.4f} [{r[key + '_lo']:+.4f}, {r[key + '_hi']:+.4f}]" if pd.notna(r[key])
                               else "" for _, r in table.iterrows()]
    t2 = pd.DataFrame({"model": table.model, **diff_cols})[table.model != FULL] if diff_cols else None
    n_valid = len(kernels_by_run[FULL]) if FULL in kernels_by_run else "?"
    text = ["# tile:xla ablations (valid, model-only ranking)\n",
            f"{n_valid} valid kernels. top-5 = 2 - best runtime among the 5 predicted configs / best runtime "
            "(1 = perfect); tau = Kendall's tau of the full ranking. Each seed is evaluated at the checkpoint it "
            "picked (best no-twin top-5). Kernel-bootstrap intervals are conditional on the fitted seeds and "
            "checkpoints; report seed variability separately. No fixed score threshold establishes noise.\n",
            "## Results (mean ± std over seeds)\n", md_table(t1), ""]
    if t2 is not None and len(t2):
        text += ["## Difference to the full model (per kernel, seed-averaged; 95% bootstrap interval over kernels)\n",
                 md_table(t2), ""]
    text = "\n".join(text)
    ABLATION_OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ABLATION_OUT / "summary.csv", index=False)
    (ABLATION_OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text + f"\nwritten to {ABLATION_OUT / 'summary.md'} and summary.csv")


if __name__ == "__main__":
    main()
