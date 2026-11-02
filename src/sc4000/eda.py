"""Data exploration for all collections/splits. Writes tables and plots to outputs/eda/.

    uv run python scripts/run_eda.py                          # everything (slow: NLP layout files are huge)
    uv run python scripts/run_eda.py --max-graphs 20          # quick look
    uv run python scripts/run_eda.py --collections tile:xla layout:xla:default
    uv run python scripts/run_eda.py --skip-config-feat       # skip large configuration tensors

Per graph: size, number of configs, runtime spread, duplicated configs and their runtime noise,
and a content hash used to look for the same graph appearing in several splits (leakage).
"""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from sc4000.data import COLLECTIONS, SPLITS, graph_hash, iter_rows, list_graphs, load_graph, target_runtime

OUT = Path(__file__).resolve().parents[2] / "outputs" / "eda"
N_OPCODES = 120


def config_hashes(g: dict, path: Path) -> np.ndarray | None:
    """One hash per config. Layout configs are streamed from disk to keep memory low."""
    if "config_feat" in g:
        return np.array([hash(row.tobytes()) for row in g["config_feat"]])
    if "node_config_ids" in g:
        return np.array([hash(row.tobytes()) for chunk in iter_rows(path, "node_config_feat") for row in chunk])
    return None


def duplicate_stats(keys: np.ndarray, rt: np.ndarray | None) -> dict:
    """How many configs are exact duplicates, and how much their runtimes disagree (= measurement noise)."""
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    out = {"n_unique_configs": len(counts), "n_duplicate_configs": int(len(keys) - len(counts))}
    if rt is not None and out["n_duplicate_configs"] > 0:
        spreads = []
        for grp in np.flatnonzero(counts > 1):
            r = rt[inv == grp]
            spreads.append(r.max() / max(r.min(), 1e-12))
        out["dup_runtime_ratio_median"] = float(np.median(spreads))
        out["dup_runtime_ratio_max"] = float(np.max(spreads))
    return out


def analyse(collections, splits, max_graphs, skip_config_feat):
    rows = []
    opcode_counts = defaultdict(lambda: np.zeros(N_OPCODES + 1, dtype=np.int64))
    feat_min, feat_max = {}, {}

    for coll in collections:
        for split in splits:
            files = list_graphs(coll, split)[:max_graphs]
            for path in tqdm(files, desc=f"{coll} {split}"):
                with np.load(path) as f:
                    keys = [k for k in f.files if k != "node_config_feat"]
                g = load_graph(path, keys)
                n_nodes, n_cfg = len(g["node_opcode"]), len(g["config_runtime"])
                rt = target_runtime(g)
                has_rt = bool(np.any(rt > 0))  # test files carry no real runtimes
                row = {
                    "collection": coll, "split": split, "graph": path.stem,
                    "file_mb": path.stat().st_size / 1e6,
                    "n_nodes": n_nodes, "n_edges": len(g["edge_index"]),
                    "n_configs": n_cfg,
                    "n_config_nodes": len(g["node_config_ids"]) if "node_config_ids" in g else np.nan,
                    "n_distinct_opcodes": len(np.unique(g["node_opcode"])),
                    "hash": graph_hash(g),
                }
                if has_rt:
                    row |= {"rt_min": rt.min(), "rt_median": np.median(rt), "rt_max": rt.max(),
                            "rt_max_over_min": rt.max() / max(rt.min(), 1e-12)}
                if not skip_config_feat and (h := config_hashes(g, path)) is not None:
                    row |= duplicate_stats(h, rt if has_rt else None)
                rows.append(row)

                opcode_counts[(coll, split)] += np.bincount(g["node_opcode"], minlength=N_OPCODES + 1)[: N_OPCODES + 1]
                nf = g["node_feat"]
                if len(nf):
                    k = (coll, split)
                    feat_min[k] = np.minimum(feat_min.get(k, nf.min(0)), nf.min(0))
                    feat_max[k] = np.maximum(feat_max.get(k, nf.max(0)), nf.max(0))

    return pd.DataFrame(rows), opcode_counts, feat_min, feat_max


def leakage_report(df: pd.DataFrame) -> str:
    lines = []
    # Same file name across splits of one collection, and identical graph content anywhere.
    for coll, d in df.groupby("collection"):
        by_split = {s: set(d[d.split == s].graph) for s in d.split.unique()}
        for a in by_split:
            for b in by_split:
                if a < b and (common := by_split[a] & by_split[b]):
                    lines.append(f"[name overlap] {coll}: {a}/{b} share {len(common)} graph names")
    dup = df.groupby("hash").filter(lambda x: len(x) > 1)
    for h, d in dup.groupby("hash"):
        where = ", ".join(f"{r.collection}/{r.split}/{r.graph}" for r in d.itertuples())
        lines.append(f"[same content] {where}")
    # Same model under random vs default search: fine within train, but flag train<->test crossings.
    for src in ("xla", "nlp"):
        r, dflt = df[df.collection == f"layout:{src}:random"], df[df.collection == f"layout:{src}:default"]
        if len(r) and len(dflt):
            tr = set(r[r.split == "train"].graph) | set(dflt[dflt.split == "train"].graph)
            te = set(r[r.split == "test"].graph) | set(dflt[dflt.split == "test"].graph)
            lines.append(f"[random/default] layout:{src}: {len(tr & te)} names in train of one search and test of the other")
    return "\n".join(lines) or "no overlaps found"


def plots(df: pd.DataFrame):
    for col, log in [("n_nodes", True), ("n_configs", True), ("rt_max_over_min", True)]:
        if col not in df:
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        for coll, d in df[df.split == "train"].groupby("collection"):
            v = d[col].dropna()
            if len(v):
                ax.hist(np.log10(v) if log else v, bins=40, alpha=0.5, label=coll)
        ax.set_xlabel(f"log10({col})" if log else col)
        ax.set_ylabel("graphs (train)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"hist_{col}.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collections", nargs="+", default=COLLECTIONS)
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--max-graphs", type=int, default=None)
    ap.add_argument("--skip-config-feat", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df, opc, fmin, fmax = analyse(args.collections, args.splits, args.max_graphs, args.skip_config_feat)
    df.to_csv(OUT / "graphs.csv", index=False)

    agg = {"graph": "count", "file_mb": "sum", "n_nodes": ["median", "max"], "n_configs": ["median", "sum"],
           "n_config_nodes": "median"}
    for c in ("rt_max_over_min", "n_duplicate_configs", "dup_runtime_ratio_median"):
        if c in df:
            agg[c] = "median"
    summary = df.groupby(["collection", "split"]).agg(agg)
    summary.to_csv(OUT / "summary.csv")
    print(summary.to_string())

    # Opcodes: distribution per collection/split, and opcodes seen in test but never in train.
    opc_df = pd.DataFrame({f"{c}|{s}": v for (c, s), v in opc.items()})
    opc_df.index.name = "opcode"
    opc_df.to_csv(OUT / "opcode_counts.csv")
    notes = []
    for coll in args.collections:
        tr, te = opc.get((coll, "train")), opc.get((coll, "test"))
        if tr is not None and te is not None:
            unseen = np.flatnonzero((te > 0) & (tr == 0))
            notes.append(f"{coll}: opcodes in test but not train: {unseen.tolist()}")

    # node_feat columns that never vary in train -> candidates to drop.
    const = {c: np.flatnonzero(fmin[(c, "train")] == fmax[(c, "train")]).tolist()
             for c in args.collections if (c, "train") in fmin}
    for c, cols in const.items():
        notes.append(f"{c}: {len(cols)} constant node_feat columns in train: {cols}")

    report = leakage_report(df) + "\n\n" + "\n".join(notes)
    (OUT / "leakage_and_notes.txt").write_text(report)
    print("\n" + report)
    plots(df)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
