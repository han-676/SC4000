"""Turn the raw npz files into compact, model-ready files under $SC4000_DATA/processed/.

    uv run python scripts/prepare_data.py                                  # all collections
    uv run python scripts/prepare_data.py --collections tile:xla           # just one
    uv run python scripts/prepare_data.py --max-train-configs 5000         # smaller layout files
    uv run python scripts/prepare_data.py --refit --overwrite              # rebuild everything

What it does (see experiments/DATA_FINDINGS.md for why):
- node_feat: drop columns constant in train, signed log1p, standardise with train mean/std.
  Stats are fitted per group (tile / layout:xla / layout:nlp; random+default share stats) -> processed/stats_<group>.npz
- tile config_feat: same treatment (drop constant columns, log1p, standardise).
- layout node_config_feat: kept raw as int8 (values are layout dims in -1..5).
- train: exact duplicate configs are merged (runtime = mean). Layout train graphs are then randomly capped at
  --max-train-configs configs (full NLP graphs have up to 100k configs, 1.3 GB each).
- valid: no dedup; layout valid is sampled to 1000 configs per graph, like the test set.
- test: all configs in original order, so predictions map straight onto submission indices.
- tile valid/test: `twin_runtime` = measured runtime of the same config on an identical train kernel (NaN if none);
  test also looks in valid. `has_twin` marks those kernels.

Each output file keeps `config_idx` (original config indices), so results can be traced back to the raw data.
Load with sc4000.data.load_processed(collection, split).
"""
import argparse
import hashlib
import zlib
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

from sc4000.data import (COLLECTIONS, PROCESSED_DIR, SPLITS, graph_hash, iter_rows, list_graphs,
                         load_graph, processed_path, target_runtime)

GROUPS = {"tile": ["tile:xla"],
          "layout:xla": ["layout:xla:random", "layout:xla:default"],
          "layout:nlp": ["layout:nlp:random", "layout:nlp:default"]}
VALID_LAYOUT_CONFIGS = 1000  # matches the number of configs per test graph
SEED = 0


def group_of(collection: str) -> str:
    return next(g for g, cs in GROUPS.items() if collection in cs)


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


# ---------------------------------------------------------------- stats

class ColumnStats:
    """Streaming min/max (for constant columns) and mean/std of signed_log(x)."""

    def __init__(self):
        self.n, self.lo, self.hi, self.s, self.ss = 0, None, None, 0.0, 0.0

    def add(self, x: np.ndarray):
        if not len(x):
            return
        x64 = x.astype(np.float64)
        lx = signed_log(x64)
        self.lo = x64.min(0) if self.lo is None else np.minimum(self.lo, x64.min(0))
        self.hi = x64.max(0) if self.hi is None else np.maximum(self.hi, x64.max(0))
        self.n += len(x)
        self.s = self.s + lx.sum(0)
        self.ss = self.ss + (lx ** 2).sum(0)

    def finish(self) -> dict:
        keep = np.flatnonzero(self.lo != self.hi)
        mean = self.s / self.n
        std = np.sqrt(np.maximum(self.ss / self.n - mean ** 2, 0))
        return {"keep": keep, "mean": mean[keep].astype(np.float32), "std": np.maximum(std[keep], 1e-6).astype(np.float32)}


def fit_stats(group: str) -> dict:
    nodes, cfgs = ColumnStats(), ColumnStats()
    for coll in GROUPS[group]:
        for path in tqdm(list_graphs(coll, "train"), desc=f"stats {coll}"):
            g = load_graph(path, ["node_feat"] + (["config_feat"] if group == "tile" else []))
            nodes.add(g["node_feat"])
            if group == "tile":
                cfgs.add(g["config_feat"])
    st = {f"node_{k}": v for k, v in nodes.finish().items()}
    if group == "tile":
        st |= {f"cfg_{k}": v for k, v in cfgs.finish().items()}
    return st


def load_or_fit_stats(group: str, refit: bool) -> dict:
    path = PROCESSED_DIR / f"stats_{group.replace(':', '_')}.npz"
    if path.exists() and not refit:
        with np.load(path) as f:
            return dict(f)
    st = fit_stats(group)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **st)
    print(f"{group}: kept {len(st['node_keep'])}/140 node_feat columns"
          + (f", {len(st['cfg_keep'])}/24 config_feat columns" if "cfg_keep" in st else ""))
    return st


def transform(x: np.ndarray, st: dict, prefix: str) -> np.ndarray:
    x = signed_log(x[:, st[f"{prefix}_keep"]].astype(np.float64))
    return ((x - st[f"{prefix}_mean"]) / st[f"{prefix}_std"]).astype(np.float32)


# ---------------------------------------------------------------- configs

def row_key(row: np.ndarray) -> bytes:
    """16-byte digest of a config (layout configs can be >100 KB each, too big to keep as keys)."""
    return hashlib.blake2b(row.tobytes(), digest_size=16).digest()


def dedup(keys: list, rt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge identical configs: returns (index of first occurrence, mean runtime), in original order."""
    _, first, inv = np.unique(np.array(keys), return_index=True, return_inverse=True)
    mean_rt = np.bincount(inv, weights=rt) / np.bincount(inv)
    order = np.argsort(first)
    return first[order], mean_rt[order]


def gather_rows(path, key: str, idx: np.ndarray, dtype) -> np.ndarray:
    """Rows `idx` (sorted) of a big npz array, read in chunks and written straight into a `dtype` array."""
    out, start = None, 0
    for chunk in iter_rows(path, key):
        if out is None:
            out = np.empty((len(idx), *chunk.shape[1:]), dtype=dtype)
        end = start + len(chunk)
        lo, hi = np.searchsorted(idx, [start, end])
        if hi > lo:
            out[lo:hi] = chunk[idx[lo:hi] - start]
        start = end
    return out


def build_layout(path, split: str, st: dict, max_train_configs: int) -> tuple[dict, dict]:
    rng = np.random.default_rng([SEED, zlib.crc32(path.stem.encode())])  # same sample on every rerun
    g = load_graph(path, ["node_feat", "node_opcode", "edge_index", "node_config_ids", "config_runtime"])
    rt = target_runtime(g)
    n_raw = len(rt)
    n_unique = np.nan
    if split == "train":
        keys = [row_key(row) for chunk in iter_rows(path, "node_config_feat") for row in chunk]
        idx, rt = dedup(keys, rt)
        n_unique = len(idx)
        if len(idx) > max_train_configs:
            pick = np.sort(rng.choice(len(idx), max_train_configs, replace=False))
            idx, rt = idx[pick], rt[pick]
    elif split == "valid" and n_raw > VALID_LAYOUT_CONFIGS:
        idx = np.sort(rng.choice(n_raw, VALID_LAYOUT_CONFIGS, replace=False))
        rt = rt[idx]
    else:
        idx = np.arange(n_raw)
    out = {
        "node_feat": transform(g["node_feat"], st, "node"),
        "node_opcode": g["node_opcode"].astype(np.uint8),
        "edge_index": g["edge_index"].astype(np.int32),
        "node_config_ids": g["node_config_ids"].astype(np.int32),
        "node_config_feat": gather_rows(path, "node_config_feat", idx, np.int8),
        "config_runtime": rt.astype(np.float64),
        "config_idx": idx.astype(np.int64),
    }
    return out, {"n_configs_raw": n_raw, "n_unique": n_unique, "n_kept": len(idx), "has_twin": np.nan}


class TwinLookup:
    """config bytes -> mean measured runtime, over train kernels whose graph hash matches."""

    def __init__(self):
        self.table = defaultdict(lambda: defaultdict(list))

    def add(self, h: str, g: dict):
        for c, y in zip(g["config_feat"], target_runtime(g)):
            self.table[h][c.tobytes()].append(y)

    def predict(self, h: str, cfg: np.ndarray) -> np.ndarray:
        t = self.table.get(h, {})
        return np.array([np.mean(t[c.tobytes()]) if c.tobytes() in t else np.nan for c in cfg])


def build_tile_lookups() -> tuple[TwinLookup, TwinLookup]:
    """valid twins come from train only; test twins from train+valid. Only kernels that have a twin are indexed."""
    hashes = {s: {p: graph_hash(load_graph(p, ["node_opcode", "edge_index", "node_feat"]))
                  for p in tqdm(list_graphs("tile:xla", s), desc=f"hash tile {s}")} for s in SPLITS}
    need = set(hashes["valid"].values()) | set(hashes["test"].values())
    for_valid, for_test = TwinLookup(), TwinLookup()
    for s in ("train", "valid"):
        for p, h in hashes[s].items():
            if h in need:
                g = load_graph(p, ["config_feat", "config_runtime", "config_runtime_normalizers"])
                for_test.add(h, g)
                if s == "train":
                    for_valid.add(h, g)
    return for_valid, for_test


def build_tile(path, split: str, st: dict, lookups) -> tuple[dict, dict]:
    g = load_graph(path)
    rt, cfg = target_runtime(g), g["config_feat"]
    n_raw = len(rt)
    n_unique = np.nan
    idx = np.arange(n_raw)
    if split == "train":
        idx, rt = dedup([c.tobytes() for c in cfg], rt)
        n_unique = len(idx)
    out = {
        "node_feat": transform(g["node_feat"], st, "node"),
        "node_opcode": g["node_opcode"].astype(np.uint8),
        "edge_index": g["edge_index"].astype(np.int32),
        "config_feat": transform(cfg[idx], st, "cfg"),
        "config_feat_raw": cfg[idx].astype(np.int16),
        "config_runtime": rt.astype(np.float64),
        "config_idx": idx.astype(np.int64),
    }
    has_twin = np.nan
    if split != "train":
        lookup = lookups[0] if split == "valid" else lookups[1]
        twin = lookup.predict(graph_hash(g), cfg)
        out["twin_runtime"] = twin
        has_twin = bool(np.isfinite(twin).any())
        out["has_twin"] = np.array(has_twin)
    return out, {"n_configs_raw": n_raw, "n_unique": n_unique, "n_kept": len(idx), "has_twin": has_twin}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collections", nargs="+", default=COLLECTIONS)
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--max-train-configs", type=int, default=10000)
    ap.add_argument("--refit", action="store_true", help="recompute normalisation stats")
    ap.add_argument("--overwrite", action="store_true", help="rebuild files that already exist")
    args = ap.parse_args()

    rows = []
    for coll in args.collections:
        st = load_or_fit_stats(group_of(coll), args.refit)
        lookups = build_tile_lookups() if coll == "tile:xla" and set(args.splits) & {"valid", "test"} else None
        for split in args.splits:
            for path in tqdm(list_graphs(coll, split), desc=f"{coll} {split}"):
                out_path = processed_path(coll, split, path.stem)
                if out_path.exists() and not args.overwrite:
                    continue
                if coll == "tile:xla":
                    out, info = build_tile(path, split, st, lookups)
                else:
                    out, info = build_layout(path, split, st, args.max_train_configs)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out_path, **out)
                rows.append({"collection": coll, "split": split, "graph": path.stem, **info})

    if rows:
        manifest = PROCESSED_DIR / "manifest.csv"
        new = pd.DataFrame(rows)
        if manifest.exists():
            old = pd.read_csv(manifest)
            old = old[~old.set_index(["collection", "split", "graph"]).index.isin(new.set_index(["collection", "split", "graph"]).index)]
            new = pd.concat([old, new])
        new.to_csv(manifest, index=False)
        print(new.groupby(["collection", "split"])[["n_configs_raw", "n_unique", "n_kept"]].sum().to_string())
        twins = new[new.collection == "tile:xla"].groupby("split").has_twin.sum()
        print("tile kernels with a train twin:", twins.to_dict())


if __name__ == "__main__":
    main()
