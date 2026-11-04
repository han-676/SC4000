#!/usr/bin/env python
"""
TpuGraphs layout:nlp:default - TGraph-style pipeline, ablation build (handoff v3.2, section 7.1).
Derived from the layout:xla:default cluster script (tpu_xla_default.zip); 5-fold CV over train + valid graphs,
folds grouped by model family.

Stages (every stage prints the four identity hashes):
  --stage manifest          once, by Person 1: evaluation_manifest.npz + fold_manifest.csv (loads all graphs, CPU)
  --stage identity          CPU, no data: preset diff, parameter accounting, OUT path (writes nothing)
  --stage prepare           CPU, no data: write (or validate) the immutable OUT/experiment.json
  --stage check             quick check incl. structural gradient check (GPU, ~10 min) -> ends with CHECK OK
  --stage train --fold k    train fold k (resumable; exits 3 near --hours so the job resubmits)
  --stage rescore           re-evaluate the best checkpoints with other EVAL_CHUNK / FINAL_TTA
  --stage a0dump --out X    fixed-seed scores + one training step, for the freeze comparison (compare_a0.py)
  --stage predict / full    test submission from the folds / an all-data model (not part of the ablation)
Variants: --set VARIANT=<name>; every other setting is fixed (rescore may also set EVAL_CHUNK / FINAL_TTA).
"""
import os, re, sys, json, math, time, random, zipfile, argparse, warnings, hashlib, fnmatch, socket, getpass
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import kendalltau
from numpy.lib import format as npformat
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"            # contains npz/layout/nlp/default/{train,valid,test} (+ sample_submission.csv)
MANIFEST_P = BASE / "evaluation_manifest.npz"
FOLD_P = BASE / "fold_manifest.csv"
VARIANT = "a0_full"
EXPECTED_GRAPHS = 218               # train + valid of layout:nlp:default (handoff section 3)

# =============================== settings (frozen A0 defaults) ===============================
_BEFORE_SETTINGS = set(globals())
COLLECTION = "layout:nlp:default"
DATA_SEED = 42                      # folds (tie-break), MAX_CONFIGS sample, scoring permutations
TRAIN_SEED = 42                     # model init, per-epoch sampling
# folds
K_FOLDS = 5                         # TGraph: 5 folds
FOLDS_KEEP = 4                      # TGraph: keep the best 4 by validation score, average them on test
# data (Parts 2-4)
DEDUP = True; DEDUP_MODE = "min"    # TGraph: merge duplicate configs, keep the fastest
PRUNE_HOPS = 1                      # TGraph: configurable nodes + direct neighbours
MAX_CONFIGS = 10_000                # per graph kept in RAM (fixed random sample)
BIG_GRAPH_GB = 2.0                  # graphs bigger than this (int8 configs) are sampled while reading
READ_CHUNK_MB = 64
# features (Part 5)
NUM_CAT = 7; ADD_CFG_FLAG = True; DROP_ZERO_STD = True
LAYOUT_PAD_FIX = True               # node_feat[134:140] slots beyond the tensor rank -> -1 (TGraph: "changed the padding to -1")
CAT_ENCODING = "embedding"          # "embedding" (A0) | "numeric" (A4, P3 region)
# graph + model (Parts 6-7)
ADJ_MODE = "sage_sum"
USE_EDGES = True                    # False = A3: neighbour aggregates replaced by zeros (P2 region)
HIDDEN = 256; N_BLOCKS = 2; OP_EMB = 16; CAT_EMB = 4
SELF_ATTN = True; CROSS_ATTN = True; INST_NORM = True; GRAD_CKPT = True
# training (Parts 8-10)
CONFIGS_PER_GRAPH = 64              # TGraph: 128 random / 64 default collections
GRAPHS_PER_STEP = 1
EPOCHS = 50
EVAL_EVERY = 2
GPU_MEM_FRACTION = 0.6              # sets configs per step for large graphs (Sizer) -> a training setting
PAIR_MARGIN = 1.0; PAIR_TOL = 0.0; MARGIN_MODE = "fixed"; PAIR_ALPHA = 5.0; PAIR_M_MAX = 1.0
LR = 1e-3; WEIGHT_DECAY = 1e-5; WARMUP_FRAC = 0.05; LR_MIN_FRAC = 0.05; CLIP_NORM = 1.0
USE_AMP = False                     # fp16 mixed precision; off = same as the Kaggle run
# evaluation / inference (Parts 11-12)
VAL_CONFIGS = 1000; FINAL_VAL_CONFIGS = 3000; EVAL_CHUNK = 64; FINAL_TTA = 10; TRAIN_EVAL_GRAPHS = 12
# final model on ALL graphs (train + valid), no validation - not used by the ablation
FULL_EPOCHS = 100
FULL_EVAL_EVERY = 10
PREDICT_WITH = "folds"
SETTING_NAMES = [k for k in globals() if k not in _BEFORE_SETTINGS and k.isupper() and not k.startswith("_")]
A0_SETTINGS = {k: globals()[k] for k in SETTING_NAMES}

# =============================== variants (handoff 7.1 item 2) ===============================
ABLATIONS = {                                   # the single intended change of each A-variant
    "a1_no_cross":    {"CROSS_ATTN": False},
    "a2_no_se":       {"SELF_ATTN": False},
    "a3_no_edges":    {"USE_EDGES": False},
    "a4_numeric":     {"CAT_ENCODING": "numeric"},
    "a5_no_instnorm": {"INST_NORM": False},
    "a6_no_padfix":   {"LAYOUT_PAD_FIX": False},
}
REPEAT_SEEDS = (1, 2)
VARIANTS = {"a0_full": {}}
VARIANTS.update({f"a0_seed{s}": {"TRAIN_SEED": s} for s in REPEAT_SEEDS})
for name, change in ABLATIONS.items():
    VARIANTS[name] = dict(change)                                        # mandatory (seed 42)
    for s in REPEAT_SEEDS:
        VARIANTS[f"{name}_seed{s}"] = {**change, "TRAIN_SEED": s}        # optional repeats, exist from day 1
BASE_OF = lambda v: re.sub(r"_seed\d+$", "", v)                          # "a3_no_edges_seed1" -> "a3_no_edges"
MANDATORY = ["a0_full", "a0_seed1", "a0_seed2"] + list(ABLATIONS)        # the 9 required runs

# section 6.7: (parameter-name pattern, column slice or None for the whole tensor)
INACTIVE_BASE = [("f_out.bias", None)]                                   # cancels in the pairwise loss
INACTIVE_EXTRA = {
    "a1_no_cross": [("blocks.*.T", None), ("blocks.*.merge.weight", ("cols", HIDDEN, 2 * HIDDEN))],
    "a3_no_edges": [("blocks.*.f1.weight", None), ("blocks.*.f1.bias", None),
                    ("blocks.*.f2.weight", ("cols", HIDDEN, 2 * HIDDEN))],
    "a4_numeric":  [("cat.weight", None)],
}
inactive_for = lambda v: INACTIVE_BASE + INACTIVE_EXTRA.get(BASE_OF(v), [])
INACTIVE_ATOL = 1e-7
ACTIVE_MIN = 1e-10
RESCORE_KEYS = ("EVAL_CHUNK", "FINAL_TTA")

# =============================== arguments + validator (items 3-4) ===============================
ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True,
                choices=["manifest", "identity", "prepare", "check", "train", "rescore", "a0dump", "predict", "full"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--folds", type=int, nargs="*", default=None, help="rescore: folds to rescore (default all)")
ap.add_argument("--hours", type=float, default=5.5, help="stop safely before this many hours (job limit 6)")
ap.add_argument("--out", type=Path, default=None, help="a0dump: output file")
ap.add_argument("--set", nargs="*", default=[], help="only VARIANT=<name> (rescore: also EVAL_CHUNK=, FINAL_TTA=)")
ARGS = ap.parse_args()
OVERRIDES = {}
for kv in ARGS.set:
    k, v = kv.split("=", 1)
    try: OVERRIDES[k] = eval(v, {}, {})
    except Exception: OVERRIDES[k] = v
allowed = {"VARIANT"} | (set(RESCORE_KEYS) if ARGS.stage == "rescore" else set())
if set(OVERRIDES) - allowed:
    sys.exit(f"REFUSED: --set {sorted(set(OVERRIDES) - allowed)} not allowed (only {sorted(allowed)} at stage "
             f"{ARGS.stage}); the variant's change comes from its preset")
VARIANT = str(OVERRIDES.get("VARIANT", VARIANT))
if VARIANT not in VARIANTS:
    sys.exit(f"REFUSED: unknown VARIANT {VARIANT!r}; known: {', '.join(VARIANTS)}")
globals().update(VARIANTS[VARIANT])
EFFECTIVE = {k: globals()[k] for k in SETTING_NAMES}           # identity settings (before rescore-only overrides)
CHANGED = {k: {"a0": A0_SETTINGS[k], "variant": EFFECTIVE[k]} for k in SETTING_NAMES if EFFECTIVE[k] != A0_SETTINGS[k]}
assert set(CHANGED) == {k for k, v in VARIANTS[VARIANT].items() if v != A0_SETTINGS[k]}, "settings differ beyond the preset"
for k in RESCORE_KEYS:
    if k in OVERRIDES: globals()[k] = int(OVERRIDES[k])
OUT = BASE / f"out_{VARIANT}"
JOB_ID = os.environ.get("SLURM_JOB_ID", f"local{int(time.time())}")
T_START = time.time(); DEADLINE = T_START + ARGS.hours * 3600

def set_seed(s=TRAIN_SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if DEVICE.type == "cuda" else 0.0
print(f"stage {ARGS.stage} fold {ARGS.fold} | VARIANT {VARIANT} | changed {CHANGED or 'none (A0)'} | torch {torch.__version__} | "
      f"{DEVICE} {torch.cuda.get_device_name(0) if GPU_GB else ''} {GPU_GB:.1f} GB | OUT {OUT}", flush=True)

# stable per-graph id: never Python hash() (it changes between processes)
stable_id = lambda name: int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
TTA_POLICY = "rng(DATA_SEED, sha256_id(graph), p)"
def tta_perm(name, p, n): return np.random.default_rng((DATA_SEED, stable_id(name), p)).permutation(n)
def perm_digest(name, n):
    """sha256 of the FINAL_TTA scoring permutations of a graph's FINAL rows (stored in the manifest, asserted on use)."""
    return hashlib.sha256(np.stack([tta_perm(name, p, n) for p in range(A0_SETTINGS["FINAL_TTA"])]).astype(np.int64).tobytes()).hexdigest()

# =============================== data location (lazy: identity/prepare need no data) ===============================
def find_root():
    for p in [DATA_DIR, DATA_DIR / "npz", DATA_DIR / "npz_all" / "npz"]:
        if (p / "layout").is_dir(): return p
    return None
ROOT = find_root()
split_dir = lambda split: ROOT.joinpath(*COLLECTION.split(":"), split)
slug = COLLECTION.replace(":", "_")
FILES = {s: sorted(split_dir(s).glob("*.npz")) for s in ("train", "valid", "test")} if ROOT else None
SAMPLE_SUB = next((p for p in [DATA_DIR / "sample_submission.csv", ROOT.parent / "sample_submission.csv"] if p.exists()), None) if ROOT else None

def require_data():
    if not FILES or not FILES["train"] or not FILES["test"]:
        sys.exit(f"no {COLLECTION} train/test files under {DATA_DIR} - upload data as in the handoff, section 8")

def kendall(s, t):
    v = kendalltau(s, t)[0]; return float(v) if np.isfinite(v) else 0.0

# =============================== Part 2: loading and cleaning ===============================
def npz_header(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"): continue
            with z.open(name) as f:
                v = npformat.read_magic(f)
                shape, _, dtype = npformat.read_array_header_1_0(f) if v == (1, 0) else npformat.read_array_header_2_0(f)
            out[name[:-4]] = (shape, dtype)
    return out

def iter_rows(path, key, chunk_mb=READ_CHUNK_MB):
    z = zipfile.ZipFile(path); f = z.open(key + ".npy")
    v = npformat.read_magic(f)
    shape, fortran, dtype = npformat.read_array_header_1_0(f) if v == (1, 0) else npformat.read_array_header_2_0(f)
    try:
        row = int(np.prod(shape[1:])) * dtype.itemsize
        per = max(1, int(chunk_mb * 2**20 // max(row, 1))); start = 0
        while start < shape[0]:
            n = min(per, shape[0] - start); buf = f.read(n * row)
            assert len(buf) == n * row, "short read"
            yield start, np.frombuffer(buf, dtype=dtype).reshape((n,) + tuple(shape[1:]))
            start += n
    finally:
        f.close(); z.close()

def _check_cfg(b, name):
    if not np.array_equal(b, np.round(b)) or b.min() < -1 or b.max() > 5:
        raise ValueError(f"{name}: config values not whole numbers in [-1, 5]")

def read_cfg_int8(path):
    out = np.empty(npz_header(path)["node_config_feat"][0], dtype=np.int8)
    for s, b in iter_rows(path, "node_config_feat"):
        _check_cfg(b, Path(path).stem); out[s:s + len(b)] = b
    return out

def read_cfg_rows(path, rows):
    shape = npz_header(path)["node_config_feat"][0]
    out = np.empty((len(rows),) + tuple(shape[1:]), np.int8); j = 0
    for s, b in iter_rows(path, "node_config_feat"):
        sel = rows[(rows >= s) & (rows < s + len(b))]
        if len(sel):
            v = b[sel - s]; _check_cfg(v, Path(path).stem); out[j:j + len(sel)] = v; j += len(sel)
    return out

def check_arrays(nf, op, e, ids, cfg, rt, labeled, name):
    n = len(op)
    assert nf.shape == (n, 140) and np.isfinite(nf).all(), f"{name}: bad node_feat"
    assert e.ndim == 2 and e.shape[1] == 2 and (len(e) == 0 or (e.min() >= 0 and e.max() < n)), f"{name}: bad edge_index"
    assert len(ids) and ids.min() >= 0 and ids.max() < n and len(np.unique(ids)) == len(ids), f"{name}: bad node_config_ids"
    assert cfg.shape[1:] == (len(ids), 18) and len(cfg) == len(rt), f"{name}: config shape mismatch"
    if labeled: assert np.isfinite(rt).all() and (rt > 0).all(), f"{name}: non-positive runtime"

def dedup(cfg, rt):
    flat = np.ascontiguousarray(cfg.reshape(len(cfg), -1))
    _, inv = np.unique(flat.view(np.dtype((np.void, flat.shape[1]))).ravel(), return_inverse=True); inv = inv.ravel()
    order = np.lexsort((rt, inv)); first = np.r_[True, inv[order][1:] != inv[order][:-1]]
    keep = np.sort(order[first])
    if DEDUP_MODE == "median":
        return keep, pd.Series(rt).groupby(inv).median().to_numpy()[inv[keep]]
    return keep, rt[keep]

# =============================== Part 3: pruning ===============================
def prune_graph(n, e, ids, hops):
    keep = np.zeros(n, bool); keep[ids] = True; frontier = keep.copy()
    for _ in range(hops):
        nb = np.zeros(n, bool)
        nb[e[frontier[e[:, 1]], 0]] = True; nb[e[frontier[e[:, 0]], 1]] = True
        frontier = nb & ~keep; keep |= nb
        if not frontier.any(): break
    new_id = np.full(n, -1, np.int64); new_id[keep] = np.arange(keep.sum())
    return keep, new_id

def apply_prune(nf, op, e, ids):
    if not PRUNE_HOPS: return nf, op, e, ids
    keep, new = prune_graph(len(op), e, ids, PRUNE_HOPS)
    m = keep[e[:, 0]] & keep[e[:, 1]]
    return nf[keep], op[keep], new[e[m]], new[ids]

# =============================== Part 4: graphs in RAM ===============================
class GMem:
    def __init__(self, path, cap=MAX_CONFIGS):
        name = Path(path).stem; h = npz_header(path); C, nc, _ = h["node_config_feat"][0]
        with np.load(path) as z:
            nf = z["node_feat"].astype(np.float32); op = z["node_opcode"].astype(np.int64)
            e = z["edge_index"].astype(np.int64); ids = z["node_config_ids"].astype(np.int64)
            rt = z["config_runtime"].astype(np.float64)
        if cap and C * nc * 18 / 1e9 > BIG_GRAPH_GB:
            pre = np.sort(np.random.default_rng(DATA_SEED).choice(C, min(C, 3 * cap), replace=False))
            cfg, rt_all, idx = read_cfg_rows(path, pre), rt[pre], pre
        else:
            cfg, rt_all, idx = read_cfg_int8(path), rt, np.arange(C)
        check_arrays(nf, op, e, ids, cfg, rt_all, True, name)
        keep, rt_k = dedup(cfg, rt_all) if DEDUP else (np.arange(len(rt_all)), rt_all)
        cfg, idx = cfg[keep], idx[keep]
        if cap and len(rt_k) > cap:
            r = np.sort(np.random.default_rng(DATA_SEED).choice(len(rt_k), cap, replace=False)); cfg, rt_k, idx = cfg[r], rt_k[r], idx[r]
        self.name = name
        self.node_feat, self.node_opcode, self.edge_index, self.node_config_ids = apply_prune(nf, op, e, ids)
        self.config_feat, self.runtime, self.config_index = np.ascontiguousarray(cfg), rt_k, idx
        self.stats = dict(raw_nodes=len(op), nodes=len(self.node_opcode), configs_raw=C, configs=len(rt_k))
    n = property(lambda self: len(self.node_opcode))
    c = property(lambda self: len(self.runtime))
    def cfg(self, rows): return self.config_feat[np.asarray(rows)]          # exactly the requested order

def load_graphs(files, tag):
    t0, gs = time.time(), []
    for i, f in enumerate(files):
        gs.append(GMem(f))
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            el = time.time() - t0
            print(f"  {tag}: {i+1}/{len(files)} | {el/60:.1f} min | ETA {el/(i+1)*(len(files)-i-1)/60:.1f} min | "
                  f"configs in RAM {sum(g.config_feat.nbytes for g in gs if g.config_feat is not None)/1e9:.1f} GB", flush=True)
    return gs

def load_test(path):
    name = Path(path).stem
    with np.load(path) as z:
        nf = z["node_feat"].astype(np.float32); op = z["node_opcode"].astype(np.int64)
        e = z["edge_index"].astype(np.int64); ids = z["node_config_ids"].astype(np.int64)
    cfg = read_cfg_int8(path)
    nf, op, e, ids = apply_prune(nf, op, e, ids)
    g = SimpleNamespace(name=name, node_feat=nf, node_opcode=op, edge_index=e, node_config_ids=ids, config_feat=cfg, n=len(op), c=len(cfg))
    g.cfg = lambda rows, cf=cfg: cf[np.asarray(rows)]
    return g

# =============================== folds (train + valid, grouped by model family) ===============================
def family(name):
    n = re.sub(r"_batch_size_\d+|_batch_\d+", "", name)                  # nlp: _batch_size_16 | xla: _batch_128
    n = re.sub(r"\.\d+x\d+\.(fp16|fp32|bf16)", "", n)                     # xla: resnet50.4x4.fp16 -> resnet50
    return re.sub(r"_(train|test|inference|eval)$", "", n)

def make_folds(names, k=K_FOLDS):
    fam = pd.Series([family(n) for n in names])
    counts = fam.value_counts()
    rng = random.Random(DATA_SEED); names_sorted = sorted(counts.index)       # deterministic: alphabetical, then seeded tie-break
    tie = {f: rng.random() for f in names_sorted}
    order = sorted(names_sorted, key=lambda f: (-counts[f], tie[f]))          # biggest families first, balanced greedily
    load, fold_of = [0] * k, {}
    for f in order:
        j = int(np.argmin(load)); fold_of[f] = j; load[j] += counts[f]
    return np.array([fold_of[f] for f in fam])

ALL_FILES = FILES["train"] + FILES["valid"] if FILES else []
FOLD_OF = make_folds([f.stem for f in ALL_FILES]) if ALL_FILES else np.zeros(0, int)

# =============================== Part 5: features ===============================
class Normalizer:
    def __init__(self, train=None, state=None):
        if state is not None:
            self.mean, self.std, self.keep = (np.asarray(state[k]) for k in ("mean", "std", "keep"))
        else:
            x = np.concatenate([g.node_feat[:, :134] for g in train]).astype(np.float64)
            self.mean, self.std = x.mean(0), x.std(0)
            self.keep = self.std > 0 if DROP_ZERO_STD else np.ones(134, bool)
        self.std_safe = np.where(self.std > 0, self.std, 1.0)
        self.n_dim = int(self.keep.sum()) + int(ADD_CFG_FLAG)
    def state(self): return dict(mean=self.mean, std=self.std, keep=self.keep)
    def nodes(self, g):
        z = ((g.node_feat[:, :134] - self.mean) / self.std_safe)[:, self.keep].astype(np.float32)
        if ADD_CFG_FLAG:
            flag = np.zeros((g.n, 1), np.float32); flag[g.node_config_ids] = 1; z = np.concatenate([z, flag], 1)
        return z
    @staticmethod
    def layout_codes(g):
        lay = np.clip(np.asarray(g.node_feat[:, 134:140]), -1, 5).astype(np.int64)
        if LAYOUT_PAD_FIX:
            rank = (np.asarray(g.node_feat[:, 21:27]) > 0).sum(1)
            lay = np.where(np.arange(6)[None] >= rank[:, None], -1, lay)
        return lay + 1
    @staticmethod
    def config_codes(c): return np.asarray(c).astype(np.int64) + 1

# =============================== Part 6: graph matrix ===============================
def sum_adjacency(e, n):
    r = np.concatenate([e[:, 0], e[:, 1]]); c = np.concatenate([e[:, 1], e[:, 0]])
    return torch.sparse_coo_tensor(torch.from_numpy(np.stack([r, c])), torch.ones(len(r)), (n, n)).coalesce()

def sym_adjacency(e, n):
    r = np.concatenate([e[:, 0], e[:, 1], np.arange(n)]); c = np.concatenate([e[:, 1], e[:, 0], np.arange(n)])
    A = torch.sparse_coo_tensor(torch.from_numpy(np.stack([r, c])), torch.ones(len(r)), (n, n)).coalesce()
    i, v = A.indices(), A.values(); deg = torch.zeros(n).index_add_(0, i[0], v)
    return torch.sparse_coo_tensor(i, v / torch.sqrt(deg[i[0]] * deg[i[1]]), (n, n)).coalesce()

class GraphBatch:
    def __init__(self, g, norm):
        self.x = torch.from_numpy(norm.nodes(g)); self.op = torch.from_numpy(np.clip(g.node_opcode, 0, 127))
        self.lay = torch.from_numpy(norm.layout_codes(g)); self.ids = torch.from_numpy(g.node_config_ids)
        self.A = sum_adjacency(g.edge_index, g.n) if ADJ_MODE == "sage_sum" else sym_adjacency(g.edge_index, g.n)
    def to(self, dev):
        return self.x.to(dev), self.op.to(dev), self.lay.to(dev), self.A.to(dev), self.ids.to(dev)

# =============================== Part 7: model ===============================
class InstanceNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.b = nn.Parameter(torch.zeros(d)); self.eps = eps
    def forward(self, h):
        mu = h.mean(0, keepdim=True); var = h.var(0, unbiased=False, keepdim=True)
        return (h - mu) / torch.sqrt(var + self.eps) * self.w + self.b

class Block(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.norm = InstanceNorm(H) if INST_NORM else nn.Identity()
        self.f1 = nn.Linear(H, H); self.f2 = nn.Linear(2 * H, H)
        self.se = nn.Sequential(nn.Linear(H, H // 8), nn.ReLU(), nn.Linear(H // 8, H), nn.Sigmoid()) if SELF_ATTN else None
        self.T = nn.Parameter(torch.ones(1))
        self.merge = nn.Linear(2 * H, H); self.act = nn.GELU()       # always 2H: A1 zero-fills the cross half (handoff 6.2)

    # >>> P2 REGION A1/A3: Block.forward (cross zero-fill, neighbour zero-fill) >>>
    def forward(self, e, A):
        N, K, H = e.shape
        z = self.norm(e)
        if USE_EDGES:
            nb = torch.sparse.mm(A, self.f1(z).reshape(N, K * H).to(A.dtype)).reshape(N, K, H).to(z.dtype)
        else:
            nb = torch.zeros_like(z)
        s = F.normalize(self.f2(torch.cat([z, nb], -1)), dim=-1)
        eta = s * self.se(s) if self.se is not None else s
        cross = eta * torch.softmax(eta / self.T, dim=1) if CROSS_ATTN else torch.zeros_like(eta)
        return e + self.act(self.merge(torch.cat([eta, cross], -1)))
    # <<< P2 REGION <<<

class TGraphModel(nn.Module):
    # >>> P3 REGION A4: TGraphModel.__init__ / forward (numeric encoding, num_proj) >>>
    def __init__(self, n_num):
        super().__init__()
        self.cat = nn.Embedding(NUM_CAT, CAT_EMB); self.op = nn.Embedding(128, OP_EMB)
        self.f_in = nn.Sequential(nn.Linear(n_num + OP_EMB + 24 * CAT_EMB, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.blocks = nn.ModuleList([Block(HIDDEN) for _ in range(N_BLOCKS)])
        self.f_out = nn.Linear(HIDDEN, 1)
        assert CAT_ENCODING in ("embedding", "numeric"), f"unknown CAT_ENCODING {CAT_ENCODING!r}"
        # A4: one shared scalar -> CAT_EMB projection for layout and config values (handoff 6.5). Built last, so every
        # other parameter gets the same initial values as A0 for the same seed; absent in every other variant.
        self.num_proj = nn.Linear(1, CAT_EMB) if CAT_ENCODING == "numeric" else None
    def encode(self, codes):
        """codes 0..6 (= value + 1, after the padding policy) -> (..., CAT_EMB): A0 embedding | A4 num_proj((code - 1) / 5)."""
        if self.num_proj is None: return self.cat(codes)
        return self.num_proj(((codes - 1).to(self.num_proj.weight.dtype) / 5).unsqueeze(-1))
    def forward(self, x, op, lay, A, ids, cfg):
        N, K = x.shape[0], cfg.shape[0]
        static = torch.cat([x, self.op(op), self.encode(lay).reshape(N, -1)], -1)
        c = torch.zeros(N, K, 18 * CAT_EMB, device=x.device, dtype=static.dtype)
        c[ids] = self.encode(cfg).reshape(K, len(ids), -1).transpose(0, 1).to(c.dtype)
        h = self.f_in(torch.cat([static.unsqueeze(1).expand(N, K, -1), c], -1))
        for blk in self.blocks:
            h = checkpoint(blk, h, A, use_reentrant=False) if (GRAD_CKPT and self.training and torch.is_grad_enabled()) else blk(h, A)
        return self.f_out(h.mean(0)).squeeze(-1)
    # <<< P3 REGION <<<

# =============================== structural parameter accounting (handoff 6.7) ===============================
def inactive_views(model, specs, grads=False):
    """[(name, slice_spec, tensor view)] for every structurally inactive tensor / slice (parameters, or their .grad)."""
    params = dict(model.named_parameters()); out = []
    for pat, sl in specs:
        hits = [n for n in params if fnmatch.fnmatchcase(n, pat)]
        assert hits, f"inactive pattern {pat!r} matches no parameter"
        for n in hits:
            t = params[n].grad if grads else params[n]
            out.append((n, sl, None if t is None else (t if sl is None else t[:, sl[1]:sl[2]])))
    return out

def param_accounting(model, variant=None):
    variant = variant or VARIANT
    total = sum(p.numel() for p in model.parameters())
    inactive = [dict(name=n, slice=None if sl is None else list(sl), numel=int(v.numel()))
                for n, sl, v in inactive_views(model, inactive_for(variant))]
    return dict(param_count_total=int(total), inactive_params=inactive,
                param_count_effective=int(total - sum(d["numel"] for d in inactive)))

def gradient_check(model, variant=None):
    """After one backward pass: every inactive slice <= INACTIVE_ATOL, every other part of every parameter > ACTIVE_MIN."""
    variant = variant or VARIANT; params = dict(model.named_parameters())
    inactive = inactive_views(model, inactive_for(variant), grads=True)
    bad, inact_max = [], 0.0
    for n, sl, g in inactive:
        m = 0.0 if g is None else float(g.abs().max())
        inact_max = max(inact_max, m)
        if m > INACTIVE_ATOL: bad.append(f"inactive {n}{'' if sl is None else sl} has |grad| max {m:.3e}")
    whole = {n for n, sl, _ in inactive if sl is None}
    cols = {}
    for n, sl, _ in inactive:
        if sl is not None: cols.setdefault(n, []).append(sl)
    act_min, act_name = float("inf"), None
    for n, p in params.items():
        if n in whole: continue
        if p.grad is None: bad.append(f"active {n} has no gradient"); continue
        g = p.grad
        if n in cols:
            mask = torch.ones(g.shape[1], dtype=torch.bool, device=g.device)
            for _, a, b in cols[n]: mask[a:b] = False
            g = g[:, mask]
        s = float(g.abs().sum())
        if s < act_min: act_min, act_name = s, n
        if not s > ACTIVE_MIN: bad.append(f"active {n} has |grad| sum {s:.3e}")
    return bad, inact_max, act_min, act_name

# =============================== hashes + manifest (items 1c, 5) ===============================
sha256_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def data_manifest_hash():
    if not FILES: return None
    lines = sorted(f"{s}/{f.name}:{f.stat().st_size}" for s in ("train", "valid", "test") for f in FILES[s])
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()

def hashes():
    return dict(source_hash=sha256_file(__file__), data_manifest_hash=data_manifest_hash(),
                fold_hash=sha256_file(FOLD_P) if FOLD_P.exists() else None,
                eval_hash=sha256_file(MANIFEST_P) if MANIFEST_P.exists() else None)

def print_hashes(h=None):
    h = h or hashes()
    for k, v in h.items(): print(f"  {k:19s} {v or 'NOT AVAILABLE'}")
    return h

class Manifest:
    """evaluation_manifest.npz: per graph the kept pool, VAL / FINAL rows (ragged -> flat + offsets), sha256 of the FINAL permutations."""
    RAGGED = ("pool_ids", "val_pos", "val_ids", "final_pos", "final_ids")
    def __init__(self, path=MANIFEST_P):
        if not Path(path).exists(): sys.exit(f"missing {path} - it ships in the frozen package (Person 1: --stage manifest)")
        with np.load(path, allow_pickle=False) as z: self.d = {k: z[k] for k in z.files}
        self.names = [str(n) for n in self.d["name"]]; self.idx = {n: i for i, n in enumerate(self.names)}
        self.meta = json.loads(str(self.d["meta"]))
        self.fold = dict(zip(self.names, self.d["fold"].tolist())); self.family = dict(zip(self.names, map(str, self.d["family"])))
        self.n_dim = [int(v) for v in self.d["fold_n_dim"]]
    def get(self, key, name):
        i = self.idx[name]; o = self.d[key + "_off"]; return self.d[key][o[i]:o[i + 1]].astype(np.int64)
    def check_meta(self):
        want = manifest_meta()
        diff = {k: (self.meta.get(k), v) for k, v in want.items() if self.meta.get(k) != v}
        if diff: sys.exit(f"REFUSED: evaluation manifest made with other settings: {diff}")
        if ALL_FILES and sorted(self.names) != sorted(f.stem for f in ALL_FILES):
            sys.exit("REFUSED: manifest graphs differ from the data on disk")
        if ALL_FILES and any(self.fold[f.stem] != int(k) for f, k in zip(ALL_FILES, FOLD_OF)):
            sys.exit("REFUSED: manifest folds differ from make_folds() on this data")
    def assert_rows(self, g):
        """The rows this run would use must equal the manifest (else: other data, DATA_SEED, dedup or cap)."""
        ok = (np.array_equal(g.config_index, self.get("pool_ids", g.name))
              and np.array_equal(pick_eval_configs(g.runtime, VAL_CONFIGS), self.get("val_pos", g.name))
              and np.array_equal(pick_eval_configs(g.runtime, FINAL_VAL_CONFIGS), self.get("final_pos", g.name)))
        ok = ok and perm_digest(g.name, len(self.get("final_pos", g.name))) == str(self.d["final_perm_sha256"][self.idx[g.name]])
        if not ok: sys.exit(f"REFUSED: evaluation rows / permutations of {g.name} differ from {MANIFEST_P.name}")

def manifest_meta():
    return dict(collection=COLLECTION, data_seed=DATA_SEED, max_configs=MAX_CONFIGS, big_graph_gb=BIG_GRAPH_GB, dedup=DEDUP,
                dedup_mode=DEDUP_MODE, val_configs=VAL_CONFIGS, final_val_configs=FINAL_VAL_CONFIGS,
                final_tta=A0_SETTINGS["FINAL_TTA"], k_folds=K_FOLDS, prune_hops=PRUNE_HOPS, drop_zero_std=DROP_ZERO_STD,
                add_cfg_flag=ADD_CFG_FLAG, tta_policy=TTA_POLICY)

def stage_manifest():
    require_data()
    if MANIFEST_P.exists() or FOLD_P.exists():
        sys.exit(f"REFUSED: {MANIFEST_P.name} / {FOLD_P.name} already exist; they are immutable once published")
    if len(ALL_FILES) != EXPECTED_GRAPHS:
        sys.exit(f"STOP: {len(ALL_FILES)} train + valid graphs, the handoff expects {EXPECTED_GRAPHS}; report to the team")
    names = [f.stem for f in ALL_FILES]; fams = [family(n) for n in names]
    fm = pd.DataFrame({"graph": names, "family": fams, "fold": FOLD_OF.astype(int)}).sort_values("graph")
    assert fm.groupby("family").fold.nunique().max() == 1, "a family is split across folds"
    print("graphs per fold:", fm.fold.value_counts().sort_index().to_dict(), "| families:", fm.family.nunique(), flush=True)
    gs = []
    for i, f in enumerate(ALL_FILES):
        g = GMem(f); g.config_feat = None; gs.append(g)                      # configs not needed: keep RAM low
        if (i + 1) % 20 == 0 or i + 1 == len(ALL_FILES): print(f"  loaded {i+1}/{len(ALL_FILES)}", flush=True)
    fold_n_dim = [Normalizer([g for g, k in zip(gs, FOLD_OF) if k != fold]).n_dim for fold in range(K_FOLDS)]
    rag = {k: [] for k in Manifest.RAGGED}
    for g in gs:
        vp, fp = pick_eval_configs(g.runtime, VAL_CONFIGS), pick_eval_configs(g.runtime, FINAL_VAL_CONFIGS)
        rag["pool_ids"].append(g.config_index); rag["val_pos"].append(vp); rag["val_ids"].append(g.config_index[vp])
        rag["final_pos"].append(fp); rag["final_ids"].append(g.config_index[fp])
    arr = dict(name=np.array(names), family=np.array(fams), fold=FOLD_OF.astype(np.int64), fold_n_dim=np.array(fold_n_dim),
               final_perm_sha256=np.array([perm_digest(g.name, len(pick_eval_configs(g.runtime, FINAL_VAL_CONFIGS))) for g in gs]),
               meta=np.array(json.dumps(manifest_meta(), sort_keys=True)))
    for k, v in rag.items():
        arr[k] = np.concatenate(v).astype(np.int32); arr[k + "_off"] = np.r_[0, np.cumsum([len(x) for x in v])].astype(np.int64)
    tmp = BASE / "evaluation_manifest.tmp.npz"; np.savez_compressed(tmp, **arr); os.replace(tmp, MANIFEST_P)
    fm.to_csv(FOLD_P, index=False, lineterminator="\n")
    M = Manifest(); M.check_meta()
    for g in gs: M.assert_rows(g)
    print(f"per-fold input width n_dim: {fold_n_dim}")
    print(f"wrote {MANIFEST_P.name} ({MANIFEST_P.stat().st_size/1e6:.1f} MB) and {FOLD_P.name} ({len(fm)} rows); re-read and verified")
    print_hashes(); print("MANIFEST OK")

# =============================== identity (items 4, 6) ===============================
def experiment_identity(manifest=None):
    """The immutable, variant-level identity in experiment.json; deterministic whoever computes it."""
    n_dims = manifest.n_dim if manifest else [None] * K_FOLDS
    acc = {}
    for fold, nd in enumerate(n_dims):
        torch.manual_seed(0); acc[fold] = param_accounting(TGraphModel(nd if nd else 135))   # CPU; 135 = nominal width
    first = acc[0]
    assert all(a["inactive_params"] == first["inactive_params"] for a in acc.values())
    return dict(variant=VARIANT, reference="a0_full", collection=COLLECTION, data_seed=DATA_SEED, train_seed=TRAIN_SEED,
                tta_policy=TTA_POLICY, **hashes(), changed_settings=CHANGED, all_effective_settings=EFFECTIVE,
                fold_n_dim={str(f): n for f, n in enumerate(n_dims)},
                param_count_total={str(f): a["param_count_total"] for f, a in acc.items()},
                inactive_params=first["inactive_params"],
                param_count_effective={str(f): a["param_count_effective"] for f, a in acc.items()})

IDENTITY_FIELDS = ("variant", "collection", "source_hash", "data_manifest_hash", "fold_hash", "eval_hash",
                   "data_seed", "train_seed", "all_effective_settings")

def identity_diff(stored, current):
    return {k: (stored.get(k), current.get(k)) for k in set(stored) | set(current) if stored.get(k) != current.get(k)}

def validate_experiment(must_exist=True):
    """Refuse unless OUT/experiment.json equals the identity of this run in every field."""
    p = OUT / "experiment.json"
    if not p.exists():
        if must_exist: sys.exit(f"REFUSED: {p} missing - run: python tpu_nlp.py --stage prepare --set VARIANT={VARIANT}")
        return None
    stored = json.loads(p.read_text()); current = json.loads(json.dumps(experiment_identity(Manifest())))
    diff = identity_diff(stored, current)
    if diff:
        print(f"REFUSED: {p} belongs to another run; differing fields:")
        for k, (a, b) in sorted(diff.items()): print(f"  {k}: stored {a} | now {b}")
        sys.exit("use a fresh output folder; nothing is overwritten automatically")
    return stored

def write_json_atomic(obj, path):
    tmp = Path(str(path) + ".tmp"); tmp.write_text(json.dumps(obj, indent=2)); os.replace(tmp, path)

def stage_identity():
    M = Manifest() if MANIFEST_P.exists() else None
    ident = experiment_identity(M)
    print(f"\nVARIANT {VARIANT} (base {BASE_OF(VARIANT)}) | OUT {OUT}")
    print(f"  setting diff vs a0_full: {CHANGED or 'none'} (preset {VARIANTS[VARIANT]})")
    print(f"  fold n_dim: {ident['fold_n_dim']}{'' if M else '  (no manifest: nominal width 135)'}")
    print(f"  param_count_total {ident['param_count_total']} | effective {ident['param_count_effective']}")
    for d in ident["inactive_params"]: print(f"  inactive: {d['name']}{'' if d['slice'] is None else d['slice']} ({d['numel']:,})")
    print_hashes(); print("IDENTITY OK")

def stage_prepare():
    require_data(); M = Manifest(); M.check_meta()
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / "experiment.json"
    if validate_experiment(must_exist=False) is not None:
        print(f"{p} exists and matches this run - nothing written")
    else:
        ident = experiment_identity(M); assert all(ident[k] for k in ("data_manifest_hash", "fold_hash", "eval_hash"))
        write_json_atomic(ident, p); print(f"wrote {p}")
    print_hashes(); print("PREPARE OK")

# =============================== Parts 8-10: batches, loss, optimiser ===============================
class Sizer:
    def __init__(self, model, graphs, batches, norm):
        self.bpp, self.budget = 0.0, 2e5
        if DEVICE.type == "cuda":
            big = int(np.argmax([g.n for g in graphs])); k = 8
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); model.train()
            model(*batches[big].to(DEVICE), cfg_tensor(graphs[big], np.arange(min(k, graphs[big].c)), norm)).sum().backward()
            model.zero_grad(set_to_none=True)
            self.bpp = (torch.cuda.max_memory_allocated() - base) / (graphs[big].n * k)
            self.budget = GPU_MEM_FRACTION * GPU_GB * 1e9 / self.bpp
    def k(self, g): return int(max(1, min(CONFIGS_PER_GRAPH, g.c, self.budget // g.n)))
    def summary(self, graphs):
        ks = np.array([self.k(g) for g in graphs])
        return dict(min=int(ks.min()), median=float(np.median(ks)), mean=float(ks.mean()), max=int(ks.max()),
                    graphs_below_target=int(sum(k < min(CONFIGS_PER_GRAPH, g.c) for k, g in zip(ks, graphs))),
                    bytes_per_node_config=float(self.bpp))

def cfg_tensor(g, rows, norm): return torch.from_numpy(norm.config_codes(g.cfg(rows))).to(DEVICE)

def make_epoch(graphs, sizer, rng):
    order = rng.permutation(len(graphs))
    items = [(int(gi), np.sort(rng.choice(graphs[gi].c, sizer.k(graphs[gi]), replace=False))) for gi in order]
    return [items[s:s + GRAPHS_PER_STEP] for s in range(0, len(items), GRAPHS_PER_STEP)]

def pair_loss(s, t):
    ds = s[:, None] - s[None, :]
    slower = t[:, None] > t[None, :] * (1 + PAIR_TOL)
    if not slower.any(): return s.sum() * 0.0
    m = (PAIR_ALPHA * torch.log(t[:, None] / t[None, :])).clamp(0, PAIR_M_MAX).to(s.dtype) if MARGIN_MODE == "proportional" else PAIR_MARGIN
    return F.relu(m - ds)[slower].mean()

def make_optimizer(model, total_steps):
    decay = [p for n, p in model.named_parameters() if not n.endswith(".bias")]
    no_decay = [p for n, p in model.named_parameters() if n.endswith(".bias")]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}], lr=LR)
    w = max(1, int(WARMUP_FRAC * total_steps))
    def f(s):
        if s < w: return (s + 1) / w
        p = min(1.0, (s - w) / max(1, total_steps - w))
        return LR_MIN_FRAC + (1 - LR_MIN_FRAC) * 0.5 * (1 + math.cos(math.pi * p))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)

SCALER = torch.amp.GradScaler("cuda", enabled=bool(USE_AMP and DEVICE.type == "cuda"))
def train_step(model, opt, sched, step_items, graphs, batches, norm):
    opt.zero_grad(set_to_none=True); losses = []
    for gi, rows in step_items:
        g = graphs[gi]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=SCALER.is_enabled()):
            s = model(*batches[gi].to(DEVICE), cfg_tensor(g, rows, norm))
        loss = pair_loss(s.float(), torch.from_numpy(g.runtime[rows]).to(DEVICE)) / len(step_items)
        SCALER.scale(loss).backward(); losses.append(loss.item() * len(step_items))
    SCALER.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
    SCALER.step(opt); SCALER.update(); sched.step()
    return float(np.mean(losses))

# =============================== Part 11: evaluation ===============================
def pick_eval_configs(rt, k):
    """Runtime-stratified rows (handoff 7.1 item 1b): k configs evenly spaced over the runtime-sorted pool."""
    if k is None or len(rt) <= k: return np.arange(len(rt))
    o = np.argsort(rt, kind="stable"); return np.sort(o[np.unique(np.linspace(0, len(rt) - 1, k).round().astype(int))])

@torch.no_grad()
def score_configs(model, g, b, rows, norm, n_perm=1, chunk=None):
    """Mean score over n_perm fixed shuffles; shuffle p of graph g = tta_perm(g.name, p) (independent of TRAIN_SEED)."""
    chunk = chunk or EVAL_CHUNK
    model.eval(); dev = b.to(DEVICE); total = np.zeros(len(rows))
    for p in range(n_perm):
        perm = tta_perm(g.name, p, len(rows)); sc = np.empty(len(rows))
        for s in range(0, len(rows), chunk):
            idx = perm[s:s + chunk]
            sc[idx] = model(*dev, cfg_tensor(g, rows[idx], norm)).float().cpu().numpy()
        total += sc
    model.train(); return total / n_perm

def evaluate(model, graphs, batches, norm, max_configs=VAL_CONFIGS, n_perm=1, pick=None):
    per = {}
    for i, (g, b) in enumerate(zip(graphs, batches)):
        rows = pick[i] if pick is not None else pick_eval_configs(g.runtime, max_configs)
        per[g.name] = kendall(score_configs(model, g, b, rows, norm, n_perm), g.runtime[rows])
    return float(np.mean(list(per.values()))), per

def ci95(per):
    v = np.array(list(per.values())); r = np.random.default_rng(0)
    b = [r.choice(v, len(v)).mean() for _ in range(5000)]; return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

def save_atomic(obj, path):
    tmp = Path(str(path) + ".tmp"); torch.save(obj, tmp); os.replace(tmp, path)

# =============================== stage: train one fold ===============================
def stage_train(fold):
    assert 0 <= fold < K_FOLDS
    require_data(); M = Manifest(); M.check_meta(); validate_experiment()
    (OUT / "runs").mkdir(exist_ok=True); rec_p = OUT / "runs" / f"fold{fold}_{JOB_ID}.json"
    if rec_p.exists(): sys.exit(f"REFUSED: {rec_p} exists (job records are never overwritten)")
    rec = dict(fold=fold, variant=VARIANT, job_id=JOB_ID, host=socket.gethostname(), user=getpass.getuser(),
               command=" ".join(sys.argv), start=time.strftime("%Y-%m-%d %H:%M:%S"), end=None, exit_code=None,
               resumed_from_epoch=None, configs_per_step=None)
    write_json_atomic(rec, rec_p); code = 1
    try:
        train_fold(fold, M, rec); code = 0
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1; raise
    finally:
        rec.update(end=time.strftime("%Y-%m-%d %H:%M:%S"), exit_code=code); write_json_atomic(rec, rec_p)

def train_fold(fold, M, rec):
    tag = f"fold{fold}"; state_p, best_p, done_p = OUT / f"state_{tag}.pt", OUT / f"model_{tag}.pt", OUT / f"done_{tag}.json"
    if done_p.exists():
        print(f"{tag} already finished: {done_p}"); return fold_status()
    tr_files = [f for f, k in zip(ALL_FILES, FOLD_OF) if k != fold]; va_files = [f for f, k in zip(ALL_FILES, FOLD_OF) if k == fold]
    print(f"{tag}: train {len(tr_files)} graphs | validate {len(va_files)} graphs "
          f"({sorted(set(family(f.stem) for f in va_files))[:6]}...)", flush=True)
    train = load_graphs(tr_files, "train"); valid = load_graphs(va_files, "valid")
    for g in valid: M.assert_rows(g)
    val_pick = [M.get("val_pos", g.name) for g in valid]; final_pick = [M.get("final_pos", g.name) for g in valid]
    print(f"{tag}: evaluation rows of all {len(valid)} held-out graphs equal {MANIFEST_P.name}: OK", flush=True)
    norm = Normalizer(train); TB = [GraphBatch(g, norm) for g in train]; VB = [GraphBatch(g, norm) for g in valid]
    assert norm.n_dim == M.n_dim[fold], f"input width {norm.n_dim} != manifest {M.n_dim[fold]}"
    set_seed(TRAIN_SEED + fold); model = TGraphModel(norm.n_dim).to(DEVICE)
    sizer = Sizer(model, train, TB, norm); rec["configs_per_step"] = sizer.summary(train)
    steps_per_epoch = len(make_epoch(train, sizer, np.random.default_rng(0)))
    opt, sched = make_optimizer(model, EPOCHS * steps_per_epoch)
    start, best, best_ep, hist, train_hours = 1, -2.0, 0, [], 0.0
    if state_p.exists():
        st = torch.load(state_p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        if st.get("scaler"): SCALER.load_state_dict(st["scaler"])
        start, best, best_ep, hist = st["epoch"] + 1, st["best"], st["best_ep"], st["hist"]
        train_hours = st.get("train_hours", 0.0); rec["resumed_from_epoch"] = st["epoch"]
        print(f"RESUMING {tag} after epoch {st['epoch']} (best val tau {best:.4f} at epoch {best_ep})", flush=True)
    tr_idx = sorted(np.random.default_rng(123).choice(len(train), min(TRAIN_EVAL_GRAPHS, len(train)), replace=False))
    tr_pick = [pick_eval_configs(train[i].runtime, 500) for i in tr_idx]
    print(f"{tag}: {EPOCHS} epochs x {steps_per_epoch} steps | eval every {EVAL_EVERY} | memory {sizer.bpp/1e3:.1f} KB/node-config | "
          f"configs/step {rec['configs_per_step']} | AMP {SCALER.is_enabled()}", flush=True)
    ep_times = []
    for ep in range(start, EPOCHS + 1):
        if ep_times and time.time() + 1.3 * np.mean(ep_times[-EVAL_EVERY * 2:]) * EVAL_EVERY > DEADLINE and (ep - 1) % EVAL_EVERY == 0:
            print(f"job time nearly used -> stopping before epoch {ep}; the next job resumes", flush=True); sys.exit(3)
        t0 = time.time(); rng = np.random.default_rng((TRAIN_SEED, fold, ep)); losses = []
        for step in make_epoch(train, sizer, rng):
            losses.append(train_step(model, opt, sched, step, train, TB, norm))
        ep_times.append(time.time() - t0); train_hours += ep_times[-1] / 3600
        if ep % EVAL_EVERY == 0 or ep == EPOCHS:
            vt, _ = evaluate(model, valid, VB, norm, pick=val_pick); tt = evaluate(model, [train[i] for i in tr_idx], [TB[i] for i in tr_idx], norm, pick=tr_pick)[0]
            hist.append(dict(epoch=ep, loss=float(np.mean(losses)), val_tau=vt, train_tau=tt, lr=opt.param_groups[0]["lr"],
                             hours=(time.time() - T_START) / 3600))
            flag = ""
            if vt > best:
                best, best_ep, flag = vt, ep, " *best*"
                save_atomic({"model": model.state_dict(), "norm": norm.state(), "epoch": ep, "val_tau": vt}, best_p)
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                             scaler=SCALER.state_dict() if SCALER.is_enabled() else None,
                             epoch=ep, best=best, best_ep=best_ep, hist=hist, train_hours=train_hours), state_p)
            pd.DataFrame(hist).to_csv(OUT / f"history_{tag}.csv", index=False)
            el = (time.time() - T_START) / 3600
            print(f"{tag} ep {ep:4d} | loss {np.mean(losses):.4f} | val tau {vt:+.4f} | train-graph tau {tt:+.4f} (diagnostic) | "
                  f"lr {opt.param_groups[0]['lr']:.1e} | {np.mean(ep_times[-EVAL_EVERY:]):.0f} s/epoch | job {el:.2f} h{flag}", flush=True)
    # final protocol (FINAL_VAL_CONFIGS rows, FINAL_TTA shuffles) on the last-epoch model, then on the best checkpoint
    vt_last, per_last = evaluate(model, valid, VB, norm, n_perm=FINAL_TTA, pick=final_pick)
    ck = torch.load(best_p, map_location=DEVICE, weights_only=False); model.load_state_dict(ck["model"])
    vt, per = evaluate(model, valid, VB, norm, n_perm=FINAL_TTA, pick=final_pick); lo, hi = ci95(per)
    res = dict(fold=fold, variant=VARIANT, best_epoch=ck["epoch"], val_tau_final=vt, ci95=[lo, hi], per_graph=per,
               last_epoch=EPOCHS, val_tau_last=vt_last, per_graph_last=per_last, n_valid=len(valid),
               train_hours=train_hours, configs_per_step=rec["configs_per_step"], eval_chunk=EVAL_CHUNK, final_tta=FINAL_TTA)
    print(f"\n{tag} best epoch {ck['epoch']} | FINAL val tau ({FINAL_VAL_CONFIGS} configs, {FINAL_TTA} shuffles) {vt:+.4f} "
          f"95% interval {lo:+.3f}..{hi:+.3f} | last epoch {vt_last:+.4f}\n" + pd.Series(per).round(4).to_string(), flush=True)
    write_json_atomic(res, done_p)
    fold_status()

def fold_status():
    done = [k for k in range(K_FOLDS) if (OUT / f"done_fold{k}.json").exists()]
    print(f"{VARIANT}: folds finished {done} of {K_FOLDS}", flush=True)

# =============================== stage: rescore (item 8) ===============================
def stage_rescore():
    require_data(); M = Manifest(); M.check_meta(); validate_experiment()   # identity excludes EVAL_CHUNK / FINAL_TTA
    (OUT / "rescore").mkdir(exist_ok=True); out_p = OUT / "rescore" / f"chunk{EVAL_CHUNK}_tta{FINAL_TTA}.json"
    if out_p.exists(): sys.exit(f"REFUSED: {out_p} exists (rescore files are never overwritten)")
    folds = ARGS.folds if ARGS.folds else list(range(K_FOLDS)); per, ckpts = {}, {}
    for fold in folds:
        ck_p = OUT / f"model_fold{fold}.pt"; assert ck_p.exists(), f"missing {ck_p}"
        m, norm = load_model(ck_p)
        valid = load_graphs([f for f, k in zip(ALL_FILES, FOLD_OF) if k == fold], f"fold{fold} valid")
        for g in valid: M.assert_rows(g)
        vt, p = evaluate(m, valid, [GraphBatch(g, norm) for g in valid], norm, n_perm=FINAL_TTA,
                         pick=[M.get("final_pos", g.name) for g in valid])
        per[str(fold)] = p; ckpts[str(fold)] = dict(path=ck_p.name, sha256=sha256_file(ck_p), epoch=torch.load(ck_p, map_location="cpu", weights_only=False)["epoch"])
        print(f"fold{fold}: rescored tau {vt:+.4f} (chunk {EVAL_CHUNK}, {FINAL_TTA} shuffles)", flush=True)
    allv = [v for p in per.values() for v in p.values()]
    write_json_atomic(dict(variant=VARIANT, eval_chunk=EVAL_CHUNK, final_tta=FINAL_TTA, final_val_configs=FINAL_VAL_CONFIGS,
                           tta_policy=TTA_POLICY, **hashes(), checkpoints=ckpts, per_graph=per, mean_tau=float(np.mean(allv)),
                           job_id=JOB_ID, time=time.strftime("%Y-%m-%d %H:%M:%S")), out_p)
    print(f"mean over {len(allv)} graphs {np.mean(allv):+.4f} -> {out_p}\nRESCORE OK")

# =============================== stage: predict (Part 12) ===============================
def load_model(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    norm = Normalizer(state=ck["norm"]); m = TGraphModel(norm.n_dim).to(DEVICE); m.load_state_dict(ck["model"]); m.eval()
    return m, norm

def stage_predict(mode=None):
    require_data(); mode = mode or PREDICT_WITH
    models, used = [], []
    if mode in ("folds", "both"):
        res = [json.load(open(OUT / f"done_fold{k}.json")) for k in range(K_FOLDS) if (OUT / f"done_fold{k}.json").exists()]
        assert res, "no finished folds"
        cv = pd.DataFrame([dict(fold=r["fold"], best_epoch=r["best_epoch"], val_tau=r["val_tau_final"], n_valid=r["n_valid"]) for r in res])
        keep = cv.sort_values("val_tau", ascending=False).fold.head(FOLDS_KEEP).tolist()
        allper = {k: v for r in res for k, v in r["per_graph"].items()}
        print("cross-validation:\n" + cv.round(4).to_string(index=False))
        print(f"CV mean over all {len(allper)} held-out graphs: {np.mean(list(allper.values())):+.4f} | folds used for test: {keep}", flush=True)
        for k in keep:
            models.append(load_model(OUT / f"model_fold{k}.pt")); used.append(f"fold{k}")
    if mode in ("full", "both"):
        assert (OUT / "model_full.pt").exists(), "no model_full.pt - run the full stage first"
        models.append(load_model(OUT / "model_full.pt")); used.append("full")
    print(f"predicting test with: {used}", flush=True)
    preds, t0 = {}, time.time()
    for i, f in enumerate(FILES["test"]):
        tg = load_test(f); total = np.zeros(tg.c)
        for m, norm in models:
            sc = score_configs(m, tg, GraphBatch(tg, norm), np.arange(tg.c), norm, n_perm=FINAL_TTA)
            total += (sc - sc.mean()) / (sc.std() + 1e-12)               # put every fold on the same scale, then average
        rank = np.argsort(total, kind="stable")
        assert sorted(rank.tolist()) == list(range(tg.c))
        preds[f"{COLLECTION}:{tg.name}"] = ";".join(map(str, rank))
        print(f"  test {i+1}/{len(FILES['test'])} | {(time.time()-t0)/60:.1f} min", flush=True)
    pd.DataFrame({"ID": list(preds), "TopConfigs": list(preds.values())}).to_csv(OUT / f"pred_{slug}_{mode}.csv", index=False)
    if SAMPLE_SUB is not None:
        sub = pd.read_csv(SAMPLE_SUB); sub["TopConfigs"] = sub.ID.map(preds).fillna(sub.TopConfigs)
        print(f"replaced {sub.ID.isin(preds).sum()} of {len(sub)} rows; other collections keep sample values")
    else:
        sub = pd.DataFrame({"ID": list(preds), "TopConfigs": list(preds.values())})
    sub.to_csv(OUT / f"submission_{mode}.csv", index=False)
    print(f"PREDICT DONE -> {OUT / f'submission_{mode}.csv'}  (models: {used})", flush=True)

# =============================== stage: final model on ALL graphs ===============================
def stage_full():
    require_data(); OUT.mkdir(parents=True, exist_ok=True)
    state_p, model_p = OUT / "state_full.pt", OUT / "model_full.pt"
    if model_p.exists() and (OUT / "done_full.json").exists():
        print("full model already trained"); return stage_predict("full")
    print(f"FULL: training one model on all {len(ALL_FILES)} graphs (train + valid) for {FULL_EPOCHS} epochs, no validation", flush=True)
    allg = load_graphs(ALL_FILES, "all")
    norm = Normalizer(allg); TB = [GraphBatch(g, norm) for g in allg]
    set_seed(TRAIN_SEED); model = TGraphModel(norm.n_dim).to(DEVICE)
    sizer = Sizer(model, allg, TB, norm)
    spe = len(make_epoch(allg, sizer, np.random.default_rng(0)))
    opt, sched = make_optimizer(model, FULL_EPOCHS * spe)
    start, hist = 1, []
    if state_p.exists():
        st = torch.load(state_p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        if st.get("scaler"): SCALER.load_state_dict(st["scaler"])
        start, hist = st["epoch"] + 1, st["hist"]
        print(f"RESUMING full model after epoch {st['epoch']}", flush=True)
    tr_idx = sorted(np.random.default_rng(123).choice(len(allg), min(TRAIN_EVAL_GRAPHS, len(allg)), replace=False))
    tr_pick = [pick_eval_configs(allg[i].runtime, 500) for i in tr_idx]
    print(f"FULL: {FULL_EPOCHS} epochs x {spe} steps | memory {sizer.bpp/1e3:.1f} KB/node-config | AMP {SCALER.is_enabled()}", flush=True)
    ep_times = []
    for ep in range(start, FULL_EPOCHS + 1):
        if ep_times and (ep - 1) % FULL_EVAL_EVERY == 0 and time.time() + 1.3 * np.mean(ep_times[-10:]) * FULL_EVAL_EVERY > DEADLINE:
            print(f"job time nearly used -> stopping before epoch {ep}; the next job resumes", flush=True); sys.exit(3)
        t0 = time.time(); rng = np.random.default_rng((TRAIN_SEED, 99, ep)); losses = []
        for step in make_epoch(allg, sizer, rng):
            losses.append(train_step(model, opt, sched, step, allg, TB, norm))
        ep_times.append(time.time() - t0)
        if ep % FULL_EVAL_EVERY == 0 or ep == FULL_EPOCHS:
            tt = evaluate(model, [allg[i] for i in tr_idx], [TB[i] for i in tr_idx], norm, pick=tr_pick)[0]
            hist.append(dict(epoch=ep, loss=float(np.mean(losses)), train_tau=tt, lr=opt.param_groups[0]["lr"]))
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                             scaler=SCALER.state_dict() if SCALER.is_enabled() else None, epoch=ep, hist=hist), state_p)
            pd.DataFrame(hist).to_csv(OUT / "history_full.csv", index=False)
            print(f"full ep {ep:4d} | loss {np.mean(losses):.4f} | train-graph tau {tt:+.4f} | lr {opt.param_groups[0]['lr']:.1e} | "
                  f"{np.mean(ep_times[-FULL_EVAL_EVERY:]):.0f} s/epoch | job {(time.time() - T_START) / 3600:.2f} h", flush=True)
    save_atomic({"model": model.state_dict(), "norm": norm.state(), "epoch": FULL_EPOCHS}, model_p)   # last epoch = final model
    json.dump(dict(epochs=FULL_EPOCHS, graphs=len(allg), hist=hist), open(OUT / "done_full.json", "w"), indent=2)
    print(f"FULL model saved -> {model_p}", flush=True)
    stage_predict("full")

# =============================== stage: A0 dump for the freeze comparison (handoff 7.3) ===============================
def small_graph_files(k):
    hdr = pd.DataFrame([dict(f=f, n=npz_header(f)["node_opcode"][0][0]) for f in ALL_FILES]).sort_values("n", kind="stable")
    return [Path(p) for p in hdr.f.iloc[:k]]

def stage_a0dump():
    require_data(); assert ARGS.out, "--out required"
    gs = load_graphs(small_graph_files(3), "a0dump"); norm = Normalizer(gs); B = [GraphBatch(g, norm) for g in gs]
    rows = [pick_eval_configs(g.runtime, 64) for g in gs]
    set_seed(TRAIN_SEED); model = TGraphModel(norm.n_dim).to(DEVICE)
    init = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    scores = [score_configs(model, g, b, r, norm) for g, b, r in zip(gs, B, rows)]
    opt, sch = make_optimizer(model, 100)
    train_step(model, opt, sch, [(0, rows[0])], gs, B, norm)
    after = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(dict(variant=VARIANT, source_hash=sha256_file(__file__), graphs=[g.name for g in gs], rows=rows,
                    init=init, scores=scores, after_step=after, param_count_total=sum(p.numel() for p in model.parameters())), ARGS.out)
    print(f"A0 dump ({VARIANT}, graphs {[g.name for g in gs]}) -> {ARGS.out}")

# =============================== stage: quick check (terminal) ===============================
def stage_check():
    require_data(); M = Manifest(); M.check_meta()
    ident = experiment_identity(M)
    print(f"\n[0] VARIANT {VARIANT} | OUT {OUT}\n    setting diff vs a0_full: {CHANGED or 'none'}")
    print(f"    param_count_total {ident['param_count_total']} | param_count_effective {ident['param_count_effective']}")
    print_hashes()
    print("\n[1] folds (train + valid, grouped by model family):")
    fc = pd.Series(FOLD_OF).value_counts().sort_index()
    print("    graphs per fold:", fc.to_dict(), "| families:", len(set(family(f.stem) for f in ALL_FILES)))
    fams = pd.DataFrame({"fam": [family(f.stem) for f in ALL_FILES], "fold": FOLD_OF})
    assert fams.groupby("fam").fold.nunique().max() == 1, "a family is split across folds"
    print("    every family sits in exactly one fold: OK")
    hdr = pd.DataFrame([dict(f=f, n=npz_header(f)["node_opcode"][0][0]) for f in ALL_FILES]).sort_values("n")
    small = [Path(p) for p in hdr.f.iloc[:12]] + [Path(hdr.f.iloc[-1])]            # 12 smallest + the largest graph
    print(f"\n[2] loading {len(small)} graphs (12 smallest + largest) ...", flush=True)
    gs = load_graphs(small, "check"); norm = Normalizer(gs[:-1])
    for g in gs: M.assert_rows(g)
    print("    evaluation rows + permutations equal the manifest: OK")
    nf = np.concatenate([g.node_feat for g in gs]); rank = (nf[:, 21:27] > 0).sum(1); lay = nf[:, 134:140].astype(np.int64)
    beyond = lay[np.arange(6)[None] >= rank[:, None]]
    print(f"    layout slots beyond tensor rank that are 0: {np.mean(beyond == 0):.2%} (LAYOUT_PAD_FIX={LAYOUT_PAD_FIX}; "
          f"{'OK' if np.mean(beyond == 0) > 0.99 else 'WARNING - padding is not 0'})")
    assert np.array_equal(gs[0].cfg(np.array([3, 1, 2])), gs[0].config_feat[[3, 1, 2]]), "cfg order not preserved"
    print("    configs returned in the requested order: OK")
    B = [GraphBatch(g, norm) for g in gs]
    set_seed(); model = TGraphModel(norm.n_dim).to(DEVICE)
    sizer = Sizer(model, gs, B, norm)
    print(f"\n[3] check model {sum(p.numel() for p in model.parameters()):,} params | memory {sizer.bpp/1e3:.1f} KB per node x config | "
          f"largest graph ({gs[-1].n:,} nodes after pruning) gets {sizer.k(gs[-1])} configs per step")
    # structural gradient check: one backward pass on a fresh model
    gi = next(i for i in range(len(gs)) if len(np.unique(gs[i].runtime)) > 1)
    rows = np.sort(np.random.default_rng(0).choice(gs[gi].c, min(sizer.k(gs[gi]), gs[gi].c), replace=False))
    model.train(); model.zero_grad(set_to_none=True)
    s = model(*B[gi].to(DEVICE), cfg_tensor(gs[gi], rows, norm))
    assert torch.isfinite(s).all(), "non-finite scores"
    pair_loss(s.float(), torch.from_numpy(gs[gi].runtime[rows]).to(DEVICE)).backward()
    bad, imax, amin, aname = gradient_check(model)
    print(f"\n[4] forward finite: OK | structural gradient check ({len(rows)} configs of {gs[gi].name}):")
    for d in ident["inactive_params"]: print(f"    inactive: {d['name']}{'' if d['slice'] is None else d['slice']} ({d['numel']:,})")
    print(f"    thresholds: INACTIVE_ATOL {INACTIVE_ATOL:g} | ACTIVE_MIN {ACTIVE_MIN:g}")
    print(f"    observed: inactive |grad| max {imax:.3e} | smallest active |grad| sum {amin:.3e} ({aname})")
    if bad: print("    FAILED:\n      " + "\n      ".join(bad)); sys.exit("CHECK FAILED: structural gradient check")
    print("    structural gradient check: OK")
    model.zero_grad(set_to_none=True)
    print("\n[5] learning check: 150 steps on 4 small graphs, tau on UNSEEN configs", flush=True)
    sm = list(range(4)); held = {i: np.sort(np.random.default_rng(i).choice(gs[i].c, min(512, gs[i].c), replace=False)) for i in sm}
    pool = {i: np.setdiff1d(np.arange(gs[i].c), held[i]) for i in sm}
    before = [kendall(score_configs(model, gs[i], B[i], held[i], norm), gs[i].runtime[held[i]]) for i in sm]
    opt, sch = make_optimizer(model, 150); rng = np.random.default_rng(0); losses = []; t0 = time.time()
    for st in range(150):
        i = sm[st % 4]; k = min(sizer.k(gs[i]), len(pool[i]))
        losses.append(train_step(model, opt, sch, [(i, np.sort(rng.choice(pool[i], k, replace=False)))], gs, B, norm))
    after = [kendall(score_configs(model, gs[i], B[i], held[i], norm), gs[i].runtime[held[i]]) for i in sm]
    print(f"    loss {np.mean(losses[:10]):.3f} -> {np.mean(losses[-10:]):.3f} | tau {np.round(before, 3)} -> {np.round(after, 3)} "
          f"-> {'LEARNS' if np.mean(after) > np.mean(before) + 0.1 else 'WARNING: little learning'}")
    # speed estimate: time per node-config from a few full-size steps on the largest graph
    g, b = gs[-1], B[-1]; rows = np.arange(sizer.k(g)); torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    t0 = time.time()
    for _ in range(3): train_step(model, opt, sch, [(len(gs) - 1, rows)], gs, B, norm)
    torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    per_pair = (time.time() - t0) / 3 / (g.n * len(rows))
    pruned = []
    for f in ALL_FILES:
        with np.load(f) as z:
            pruned.append(int(prune_graph(len(z["node_opcode"]), z["edge_index"].astype(np.int64), z["node_config_ids"].astype(np.int64), PRUNE_HOPS)[0].sum()))
    pruned = np.array(pruned); n_train = int(len(ALL_FILES) * (K_FOLDS - 1) / K_FOLDS)
    ep_s = float(np.sort(pruned)[:n_train].sum() * CONFIGS_PER_GRAPH * per_pair + n_train * 0.02) * 1.25
    fold_h = EPOCHS * ep_s / 3600
    print(f"\n[6] speed: ~{ep_s:.0f} s per epoch ({n_train} train graphs per fold) -> {EPOCHS} epochs ~ {fold_h:.1f} h per fold "
          f"-> {math.ceil(fold_h / ARGS.hours)} job(s) of {ARGS.hours} h per fold, {K_FOLDS} folds ~ {K_FOLDS * fold_h:.1f} GPU-hours")
    print("\nCHECK OK")

{"manifest": stage_manifest, "identity": stage_identity, "prepare": stage_prepare, "check": stage_check,
 "train": lambda: stage_train(ARGS.fold), "rescore": stage_rescore, "a0dump": stage_a0dump,
 "predict": stage_predict, "full": stage_full}[ARGS.stage]()
