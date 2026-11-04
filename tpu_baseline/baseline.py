#!/usr/bin/env python
"""
BASELINE for layout:nlp:default - a TpuGraphs-style GraphSAGE model in the SAME pipeline as our best (TGraph) model.

Same as the best model:  data (dedup, 1-hop pruning, 10k config cap), z-scored node features, opcode embedding,
                         input MLP, mean pool + linear head, pairwise hinge loss, AdamW + warm-up + cosine + clipping,
                         family-grouped 5-fold CV, evaluation rows.
Different (baseline):    layout + config values fed as RAW NUMBERS (no categorical embedding, no padding fix, no flag);
                         plain GraphSAGE layers: [self ; MEAN of neighbours] -> linear -> GELU -> + residual
                         (no instance norm, no L2 norm, no SE attention, no cross-config attention).

Stages:
  --stage check              quick terminal check (small subset)
  --stage train --fold k     train fold k of the 5-fold CV (resumable; exit 3 = job time ran out -> resubmit)
  --stage cv                 all 5 folds in ONE job, data loaded once (resumable; exit 3 -> run_cv.sh resubmits)
  --stage predict            CV table + average of the best FOLDS_KEEP folds on test -> out_<RUN_NAME>/submission_folds.csv
  --stage tune               one tuning run on an INNER split of fold TUNE_FOLD's training graphs (only LR, N_LAYERS,
                             HIDDEN may be overridden) -> out_tune_lr<LR>_L<N_LAYERS>_H<HIDDEN>/tune_result.json
  --stage tune_report        table of all finished tuning runs + the decision rule (no GPU needed)
  --stage cv_report          table of all out_hp_* 5-fold runs: mean, fold std, paired delta vs REPORT_REF with a
                             family-bootstrap 95% CI, better/worse graphs, speed, memory (no GPU needed)
"""
import os, re, sys, json, math, time, random, zipfile, argparse, warnings
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import kendalltau
from numpy.lib import format as npformat
from torch.utils.checkpoint import checkpoint
from types import SimpleNamespace
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)

# =============================== settings ===============================
BASE = Path(__file__).resolve().parent
COLLECTION = "layout:nlp:default"
DATA_DIR = BASE / "data"            # contains npz/layout/nlp/default/{train,valid,test} (+ sample_submission.csv)
RUN_NAME = "baseline"               # output folder = out_<RUN_NAME>  (e.g. RUN_NAME=baseline_tuned for L0*)
DATA_SEED = 42                      # folds, config cap sample (42 = same folds as the best-model runs)
TRAIN_SEED = 42                     # model init, per-epoch sampling
# folds
K_FOLDS = 5
FOLDS_KEEP = 4
# data (identical to the best model)
DEDUP = True; DEDUP_MODE = "min"
PRUNE_HOPS = 1
MAX_CONFIGS = 10_000
BIG_GRAPH_GB = 2.0
READ_CHUNK_MB = 64
# features (BASELINE)
DROP_ZERO_STD = True
RAW_SCALE = 1.0                     # layout/config raw values are multiplied by this (1.0 = values exactly as in the data)
LAYOUT_PAD_FIX = False              # baseline: node layout used as in the data (unused slots = 0)
ADD_CFG_FLAG = False                # baseline: no is-configurable flag
# model (BASELINE)
AGGREGATION = "mean"                # "mean" (baseline) | "sum"
HIDDEN = 256                        # tuned: 64 / 128 / 256 / 512
N_LAYERS = 2                        # tuned: 2 / 3 / 4
OP_EMB = 16
GRAD_CKPT = True                    # recompute layers in backward: GPU memory only, same maths
# training (identical recipe to the best model)
CONFIGS_PER_GRAPH = 64
GRAPHS_PER_STEP = 1
EPOCHS = 50
EVAL_EVERY = 2
GPU_MEM_FRACTION = 0.6
PAIR_MARGIN = 1.0; PAIR_TOL = 0.0; MARGIN_MODE = "fixed"; PAIR_ALPHA = 5.0; PAIR_M_MAX = 1.0
LR = 1e-3                           # tuned: 3e-4 / 1e-3 / 3e-3
WEIGHT_DECAY = 1e-5; WARMUP_FRAC = 0.05; LR_MIN_FRAC = 0.05; CLIP_NORM = 1.0
USE_AMP = False
# evaluation. The baseline scores every config independently (no cross-config attention), so the chunk size and
# shuffling do not change its scores: one pass (FINAL_TTA=1) gives the same result as 10.
VAL_CONFIGS = 1000; FINAL_VAL_CONFIGS = 3000; EVAL_CHUNK = 64; FINAL_TTA = 1; TRAIN_EVAL_GRAPHS = 12
# tuning (inner split: never touches the reported held-out fold graphs)
TUNE_FOLD = 0                       # tune inside the TRAINING graphs of this fold
TUNE_HOLDOUT_FRAC = 0.15            # ~15% of those graphs (whole families) become the tuning validation set
TUNE_KEYS = {"LR", "N_LAYERS", "HIDDEN"}
TUNE_TOL = 0.01                     # decision rule: cheapest run within 0.01 tau of the best
# cv_report: compares all out_<REPORT_PREFIX>* folders (5-fold CV runs) against REPORT_REF, paired per graph
REPORT_PREFIX = "hp_"
REPORT_REF = "hp_lr0.001_w256_d2_k64"   # the default baseline setting

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["check", "train", "cv", "predict", "tune", "tune_report", "cv_report"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--hours", type=float, default=5.5, help="stop safely before this many hours (job limit 6)")
ap.add_argument("--set", nargs="*", default=[], help="override settings, e.g. --set LR=3e-4 N_LAYERS=3")
ARGS = ap.parse_args()
OVERRIDES = {}
for kv in ARGS.set:
    k, v = kv.split("=", 1); assert k in globals() and k.isupper(), f"unknown setting {k}"
    try: OVERRIDES[k] = eval(v, {}, {})
    except Exception: OVERRIDES[k] = v
    globals()[k] = OVERRIDES[k]
if ARGS.stage == "tune":
    bad = set(OVERRIDES) - TUNE_KEYS
    assert not bad, f"tune stage only allows overriding {sorted(TUNE_KEYS)}; got {sorted(bad)}"
assert AGGREGATION in ("mean", "sum"), "AGGREGATION must be 'mean' or 'sum'"

# output folder, decided AFTER --set
OUT = BASE / (f"out_tune_lr{LR:g}_L{N_LAYERS}_H{HIDDEN}" if ARGS.stage == "tune" else f"out_{RUN_NAME}")
if ARGS.stage not in ("tune_report", "cv_report"): OUT.mkdir(exist_ok=True)
# snapshot of every setting (defaults + overrides), taken before any runtime values exist
SETTINGS = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, bool))}
def effective_settings(): return dict(SETTINGS)

T_START = time.time(); DEADLINE = T_START + ARGS.hours * 3600

def set_seed(s=TRAIN_SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if DEVICE.type == "cuda" else 0.0
print(f"stage {ARGS.stage} fold {ARGS.fold} | torch {torch.__version__} | {DEVICE} {torch.cuda.get_device_name(0) if GPU_GB else ''} "
      f"{GPU_GB:.1f} GB | overrides {OVERRIDES} | out {OUT.name}", flush=True)


def find_root():
    for p in [DATA_DIR, DATA_DIR / "npz", DATA_DIR / "npz_all" / "npz"]:
        if (p / "layout").is_dir(): return p
    raise FileNotFoundError(f"no layout/ folder under {DATA_DIR} - upload data as in README")
ROOT = find_root()
SAMPLE_SUB = next((p for p in [DATA_DIR / "sample_submission.csv", ROOT.parent / "sample_submission.csv"] if p.exists()), None)
split_dir = lambda split: ROOT.joinpath(*COLLECTION.split(":"), split)
slug = COLLECTION.replace(":", "_")
FILES = {s: sorted(split_dir(s).glob("*.npz")) for s in ("train", "valid", "test")}
print("data:", ROOT, "|", " | ".join(f"{s} {len(f)}" for s, f in FILES.items()), "| sample_submission:", SAMPLE_SUB, flush=True)
assert FILES["train"] and FILES["test"], "missing train/test files"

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
                  f"configs in RAM {sum(g.config_feat.nbytes for g in gs)/1e9:.1f} GB", flush=True)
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
    n = re.sub(r"_batch_size_\d+", "", name)
    return re.sub(r"_(train|test|inference|eval)$", "", n)

def make_folds(names, k=K_FOLDS):
    fam = pd.Series([family(n) for n in names])
    counts = fam.value_counts()
    rng = random.Random(DATA_SEED); names_sorted = sorted(counts.index)            # deterministic: alphabetical, then seeded tie-break
    tie = {f: rng.random() for f in names_sorted}
    order = sorted(names_sorted, key=lambda f: (-counts[f], tie[f]))          # biggest families first, balanced greedily
    load, fold_of = [0] * k, {}
    for f in order:
        j = int(np.argmin(load)); fold_of[f] = j; load[j] += counts[f]
    return np.array([fold_of[f] for f in fam])

ALL_FILES = FILES["train"] + FILES["valid"]
FOLD_OF = make_folds([f.stem for f in ALL_FILES])

# =============================== features (BASELINE: raw numbers) ===============================
class Normalizer:
    """z-score for the 134 numeric node features (same as the best model). Layout and config values are NOT embedded:
    they are passed on as raw numbers (x RAW_SCALE)."""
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
    def layout_raw(g):
        lay = np.asarray(g.node_feat[:, 134:140], dtype=np.float32)
        if LAYOUT_PAD_FIX:
            rank = (np.asarray(g.node_feat[:, 21:27]) > 0).sum(1)
            lay = np.where(np.arange(6)[None] >= rank[:, None], -1.0, lay).astype(np.float32)
        return lay * RAW_SCALE
    @staticmethod
    def config_raw(c): return np.asarray(c).astype(np.float32) * RAW_SCALE

# =============================== graph matrix ===============================
def adjacency(e, n):
    """in- and out-neighbours together (as in the best model). mean: each row divided by the node's degree."""
    r = np.concatenate([e[:, 0], e[:, 1]]); c = np.concatenate([e[:, 1], e[:, 0]])
    v = np.ones(len(r), np.float32)
    if AGGREGATION == "mean" and len(r):
        deg = np.bincount(r, minlength=n).astype(np.float32); v = v / deg[r]
    return torch.sparse_coo_tensor(torch.from_numpy(np.stack([r, c])), torch.from_numpy(v), (n, n)).coalesce()

class GraphBatch:
    def __init__(self, g, norm):
        self.x = torch.from_numpy(norm.nodes(g)); self.op = torch.from_numpy(np.clip(g.node_opcode, 0, 127))
        self.lay = torch.from_numpy(norm.layout_raw(g)); self.ids = torch.from_numpy(g.node_config_ids)
        self.A = adjacency(g.edge_index, g.n)
    def to(self, dev):
        return self.x.to(dev), self.op.to(dev), self.lay.to(dev), self.A.to(dev), self.ids.to(dev)

# =============================== model (BASELINE: plain GraphSAGE) ===============================
class SAGELayer(nn.Module):
    """h -> h + GELU( W [ h ; mean of neighbours ] )"""
    def __init__(self, H):
        super().__init__(); self.lin = nn.Linear(2 * H, H); self.act = nn.GELU()
    def forward(self, h, A):
        N, K, H = h.shape
        nb = torch.sparse.mm(A, h.reshape(N, K * H).to(A.dtype)).reshape(N, K, H).to(h.dtype)
        return h + self.act(self.lin(torch.cat([h, nb], -1)))

class BaselineModel(nn.Module):
    def __init__(self, n_num):
        super().__init__()
        self.op = nn.Embedding(128, OP_EMB)
        self.f_in = nn.Sequential(nn.Linear(n_num + OP_EMB + 6 + 18, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.layers = nn.ModuleList([SAGELayer(HIDDEN) for _ in range(N_LAYERS)])
        self.f_out = nn.Linear(HIDDEN, 1)
    def forward(self, x, op, lay, A, ids, cfg):
        # x (N, n_num) | op (N,) | lay (N, 6) raw | ids (nc,) | cfg (K, nc, 18) raw -> one score per config (K,)
        N, K = x.shape[0], cfg.shape[0]
        static = torch.cat([x, self.op(op), lay], -1)                                    # same for every config
        c = torch.zeros(N, K, 18, device=x.device, dtype=static.dtype)                  # non-configurable nodes: zeros
        c[ids] = cfg.transpose(0, 1).to(c.dtype)
        h = self.f_in(torch.cat([static.unsqueeze(1).expand(N, K, -1), c], -1))
        for layer in self.layers:
            h = checkpoint(layer, h, A, use_reentrant=False) if (GRAD_CKPT and self.training and torch.is_grad_enabled()) else layer(h, A)
        return self.f_out(h.mean(0)).squeeze(-1)

Model = BaselineModel


# =============================== batches, loss, optimiser (same recipe as the best model) ===============================
class Sizer:
    """Measures GPU memory per node x config on the largest graph; big graphs then get fewer configs per step."""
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

def cfg_tensor(g, rows, norm): return torch.from_numpy(norm.config_raw(g.cfg(rows))).to(DEVICE)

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
def train_step(model, opt, sched, step_items, graphs, batches, norm, log=None):
    """One optimiser step. If `log` is a list, appends loss, gradient norm BEFORE clipping, clipped flag and lr."""
    opt.zero_grad(set_to_none=True); losses = []
    for gi, rows in step_items:
        g = graphs[gi]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=SCALER.is_enabled()):
            s = model(*batches[gi].to(DEVICE), cfg_tensor(g, rows, norm))
        loss = pair_loss(s.float(), torch.from_numpy(g.runtime[rows]).to(DEVICE)) / len(step_items)
        SCALER.scale(loss).backward(); losses.append(loss.item() * len(step_items))
    SCALER.unscale_(opt)
    max_norm = CLIP_NORM if CLIP_NORM else float("inf")
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm))
    lr = opt.param_groups[0]["lr"]
    SCALER.step(opt); SCALER.update(); sched.step()
    if log is not None:
        log.append(dict(loss=float(np.mean(losses)), grad_norm=gn, clipped=bool(gn > max_norm), lr=lr,
                        configs=int(sum(len(r) for _, r in step_items))))
    return float(np.mean(losses))


# =============================== Part 11: evaluation ===============================
def pick_eval_configs(rt, k):
    if k is None or len(rt) <= k: return np.arange(len(rt))
    o = np.argsort(rt, kind="stable"); return np.sort(o[np.unique(np.linspace(0, len(rt) - 1, k).round().astype(int))])

@torch.no_grad()
def score_configs(model, g, b, rows, norm, n_perm=1, chunk=EVAL_CHUNK, seed=0):
    model.eval(); dev = b.to(DEVICE); total = np.zeros(len(rows))
    for p in range(n_perm):
        perm = np.random.default_rng(seed + p).permutation(len(rows)); sc = np.empty(len(rows))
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

def guard_settings():
    """One output folder = one set of settings. Refuse to reuse a folder created with different settings."""
    p = OUT / "run_settings.json"; cur = effective_settings()
    if p.exists():
        old = json.load(open(p)); diff = {k: (old.get(k), cur.get(k)) for k in set(old) | set(cur) if old.get(k) != cur.get(k)}
        if diff:
            print(f"REFUSED: {OUT.name} was created with different settings: {diff}\n"
                  f"-> use another RUN_NAME, or delete {OUT} to start over", flush=True); sys.exit(2)
    else:
        tmp = Path(str(p) + ".tmp"); json.dump(cur, open(tmp, "w"), indent=2, sort_keys=True); os.replace(tmp, p)

def peak_gb(): return torch.cuda.max_memory_allocated() / 1e9 if DEVICE.type == "cuda" else 0.0

# =============================== core: train one model and validate it ===============================
def fit(train, valid, tag, seed_offset):
    """Trains on the graphs `train` (already loaded), validates on `valid` every EVAL_EVERY epochs, keeps the best
    checkpoint. Writes OUT/state_<tag>.pt (resume), model_<tag>.pt (best), history_<tag>.csv, steps_<tag>.csv.
    Returns the final evaluation of the best AND the last-epoch model (FINAL_VAL_CONFIGS rows, FINAL_TTA passes)."""
    state_p, best_p = OUT / f"state_{tag}.pt", OUT / f"model_{tag}.pt"
    print(f"{tag}: train {len(train)} graphs | validate {len(valid)} graphs "
          f"({sorted(set(family(g.name) for g in valid))[:6]}...)", flush=True)
    norm = Normalizer(train); TB = [GraphBatch(g, norm) for g in train]; VB = [GraphBatch(g, norm) for g in valid]
    set_seed(TRAIN_SEED + seed_offset); model = Model(norm.n_dim).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    sizer = Sizer(model, train, TB, norm)
    ks = [sizer.k(g) for g in train]; big = int(np.argmax([g.n for g in train]))
    steps_per_epoch = len(make_epoch(train, sizer, np.random.default_rng(0)))
    opt, sched = make_optimizer(model, EPOCHS * steps_per_epoch)
    start, best, best_ep, hist, steps = 1, -2.0, 0, [], []
    if state_p.exists():
        st = torch.load(state_p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        if st.get("scaler"): SCALER.load_state_dict(st["scaler"])
        start, best, best_ep, hist, steps = st["epoch"] + 1, st["best"], st["best_ep"], st["hist"], st.get("steps", [])
        print(f"RESUMING {tag} after epoch {st['epoch']} (best val tau {best:.4f} at epoch {best_ep})", flush=True)
    tr_idx = sorted(np.random.default_rng(123).choice(len(train), min(TRAIN_EVAL_GRAPHS, len(train)), replace=False))
    tr_pick = [pick_eval_configs(train[i].runtime, 500) for i in tr_idx]
    print(f"{tag}: {EPOCHS} epochs x {steps_per_epoch} steps | {n_params:,} params | memory {sizer.bpp/1e3:.1f} KB/node-config | "
          f"configs/step mean {np.mean(ks):.1f}, largest graph ({train[big].n:,} nodes) {ks[big]} | lr {LR:g} | "
          f"layers {N_LAYERS} x hidden {HIDDEN}", flush=True)
    if DEVICE.type == "cuda": torch.cuda.reset_peak_memory_stats()
    ep_times = []
    for ep in range(start, EPOCHS + 1):
        if ep_times and time.time() + 1.3 * np.mean(ep_times[-EVAL_EVERY * 2:]) * EVAL_EVERY > DEADLINE and (ep - 1) % EVAL_EVERY == 0:
            print(f"job time nearly used -> stopping before epoch {ep}; the next job resumes", flush=True); sys.exit(3)
        t0 = time.time(); rng = np.random.default_rng((TRAIN_SEED, seed_offset, ep)); losses = []; log = []
        for step in make_epoch(train, sizer, rng):
            losses.append(train_step(model, opt, sched, step, train, TB, norm, log))
        ep_times.append(time.time() - t0)
        for i, r in enumerate(log): r.update(epoch=ep, step_in_epoch=i)
        steps += log
        if ep % EVAL_EVERY == 0 or ep == EPOCHS:
            vt, _ = evaluate(model, valid, VB, norm); tt = evaluate(model, [train[i] for i in tr_idx], [TB[i] for i in tr_idx], norm, pick=tr_pick)[0]
            gn = np.array([r["grad_norm"] for r in steps[-len(log) * EVAL_EVERY:]])
            hist.append(dict(epoch=ep, loss=float(np.mean(losses)), val_tau=vt, train_tau=tt, lr=opt.param_groups[0]["lr"],
                             sec_epoch=float(np.mean(ep_times[-EVAL_EVERY:])), grad_norm_mean=float(gn.mean()),
                             grad_norm_max=float(gn.max()), clipped_frac=float(np.mean(gn > (CLIP_NORM or np.inf))),
                             peak_gpu_gb=peak_gb(), hours=(time.time() - T_START) / 3600))
            flag = ""
            if vt > best:
                best, best_ep, flag = vt, ep, " *best*"
                save_atomic({"model": model.state_dict(), "norm": norm.state(), "epoch": ep, "val_tau": vt}, best_p)
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                             scaler=SCALER.state_dict() if SCALER.is_enabled() else None,
                             epoch=ep, best=best, best_ep=best_ep, hist=hist, steps=steps), state_p)
            pd.DataFrame(hist).to_csv(OUT / f"history_{tag}.csv", index=False)
            pd.DataFrame(steps).to_csv(OUT / f"steps_{tag}.csv", index=False)
            print(f"{tag} ep {ep:4d} | loss {np.mean(losses):.4f} | val tau {vt:+.4f} | train-graph tau {tt:+.4f} | "
                  f"lr {opt.param_groups[0]['lr']:.1e} | grad {gn.mean():.2f} (clipped {np.mean(gn > (CLIP_NORM or np.inf)):.0%}) | "
                  f"{np.mean(ep_times[-EVAL_EVERY:]):.0f} s/epoch | {peak_gb():.1f} GB | job {(time.time() - T_START) / 3600:.2f} h{flag}", flush=True)
    # final evaluation: last-epoch model (still in memory) and best checkpoint, same protocol
    vt_last, per_last = evaluate(model, valid, VB, norm, FINAL_VAL_CONFIGS, FINAL_TTA)
    ck = torch.load(best_p, map_location=DEVICE, weights_only=False); model.load_state_dict(ck["model"])
    vt, per = evaluate(model, valid, VB, norm, FINAL_VAL_CONFIGS, FINAL_TTA); lo, hi = ci95(per)
    sec = [h["sec_epoch"] for h in hist]
    res = dict(tag=tag, best_epoch=ck["epoch"], val_tau_final=vt, ci95=[lo, hi], val_tau_last=vt_last,
               per_graph=per, per_graph_last=per_last, n_valid=len(valid), n_train=len(train),
               params=n_params, sec_per_epoch=float(np.mean(sec)) if sec else None, peak_gpu_gb=peak_gb(),
               configs_per_step_mean=float(np.mean(ks)), configs_per_step_largest=int(ks[big]),
               clipped_frac=float(np.mean([r["clipped"] for r in steps])) if steps else None,
               settings=dict(LR=LR, N_LAYERS=N_LAYERS, HIDDEN=HIDDEN, EPOCHS=EPOCHS, TRAIN_SEED=TRAIN_SEED, DATA_SEED=DATA_SEED))
    print(f"\n{tag} best epoch {ck['epoch']} | FINAL val tau ({FINAL_VAL_CONFIGS} configs) {vt:+.4f} 95% interval {lo:+.3f}..{hi:+.3f} "
          f"| last epoch {vt_last:+.4f}\n" + pd.Series(per).round(4).to_string(), flush=True)
    return res

# =============================== stage: train one CV fold ===============================
def stage_train(fold):
    assert 0 <= fold < K_FOLDS
    guard_settings()
    done_p = OUT / f"done_fold{fold}.json"
    if done_p.exists():
        print(f"fold{fold} already finished: {done_p}"); return maybe_predict()
    tr = [f for f, k in zip(ALL_FILES, FOLD_OF) if k != fold]; va = [f for f, k in zip(ALL_FILES, FOLD_OF) if k == fold]
    res = fit(load_graphs(tr, "train"), load_graphs(va, "valid"), f"fold{fold}", fold); res["fold"] = fold
    json.dump(res, open(done_p, "w"), indent=2)
    maybe_predict()

# =============================== stage: all 5 folds in ONE job (data loaded once) ===============================
def stage_cv():
    """Loads all train+valid graphs once, then trains every unfinished fold in order 0..4 (same splits, seeds and
    results as running the folds as separate jobs). Finished folds (done_foldK.json) are skipped; an interrupted fold
    resumes from state_foldK.pt. Exit 3 = job time nearly used -> run_cv.sh resubmits itself and continues.
    After the last fold: CV table + test prediction."""
    guard_settings()
    todo = [k for k in range(K_FOLDS) if not (OUT / f"done_fold{k}.json").exists()]
    print(f"CV in one job | folds to run: {todo} | already finished: {sorted(set(range(K_FOLDS)) - set(todo))}", flush=True)
    if todo:
        allg = load_graphs(ALL_FILES, "all")                                  # same order as ALL_FILES / FOLD_OF
        for fold in todo:
            t0 = time.time()
            train = [g for g, k in zip(allg, FOLD_OF) if k != fold]; valid = [g for g, k in zip(allg, FOLD_OF) if k == fold]
            res = fit(train, valid, f"fold{fold}", fold); res["fold"] = fold
            json.dump(res, open(OUT / f"done_fold{fold}.json", "w"), indent=2)
            print(f"fold {fold} done in {(time.time() - t0) / 3600:.2f} h | job so far {(time.time() - T_START) / 3600:.2f} h\n", flush=True)
            if DEVICE.type == "cuda": torch.cuda.empty_cache()
    stage_predict()

def maybe_predict():
    done = [k for k in range(K_FOLDS) if (OUT / f"done_fold{k}.json").exists()]
    print(f"folds finished: {done} of {K_FOLDS}", flush=True)
    if len(done) == K_FOLDS: stage_predict()

# =============================== stage: predict (CV table + fold ensemble on test) ===============================
def load_model(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    norm = Normalizer(state=ck["norm"]); m = Model(norm.n_dim).to(DEVICE); m.load_state_dict(ck["model"]); m.eval()
    return m, norm

def stage_predict():
    guard_settings()
    res = [json.load(open(OUT / f"done_fold{k}.json")) for k in range(K_FOLDS) if (OUT / f"done_fold{k}.json").exists()]
    assert res, "no finished folds"
    cv = pd.DataFrame([dict(fold=r["fold"], best_epoch=r["best_epoch"], val_tau=r["val_tau_final"], last_epoch_tau=r["val_tau_last"],
                            n_valid=r["n_valid"], sec_epoch=r["sec_per_epoch"]) for r in res])
    keep = cv.sort_values("val_tau", ascending=False).fold.head(FOLDS_KEEP).tolist()
    allper = {k: v for r in res for k, v in r["per_graph"].items()}
    allper_last = {k: v for r in res for k, v in r["per_graph_last"].items()}
    print("cross-validation:\n" + cv.round(4).to_string(index=False))
    print(f"CV mean over all {len(allper)} held-out graphs: {np.mean(list(allper.values())):+.4f} "
          f"(last-epoch models: {np.mean(list(allper_last.values())):+.4f}) | folds used for test: {keep}", flush=True)
    models = [load_model(OUT / f"model_fold{k}.pt") for k in keep]
    preds, t0 = {}, time.time()
    for i, f in enumerate(FILES["test"]):
        tg = load_test(f); total = np.zeros(tg.c)
        for m, norm in models:
            sc = score_configs(m, tg, GraphBatch(tg, norm), np.arange(tg.c), norm, n_perm=FINAL_TTA)
            total += (sc - sc.mean()) / (sc.std() + 1e-12)
        rank = np.argsort(total, kind="stable"); assert sorted(rank.tolist()) == list(range(tg.c))
        preds[f"{COLLECTION}:{tg.name}"] = ";".join(map(str, rank))
        print(f"  test {i+1}/{len(FILES['test'])} | {(time.time()-t0)/60:.1f} min", flush=True)
    if SAMPLE_SUB is not None:
        sub = pd.read_csv(SAMPLE_SUB); sub["TopConfigs"] = sub.ID.map(preds).fillna(sub.TopConfigs)
        print(f"replaced {sub.ID.isin(preds).sum()} of {len(sub)} rows; other collections keep sample values")
    else:
        sub = pd.DataFrame({"ID": list(preds), "TopConfigs": list(preds.values())})
    sub.to_csv(OUT / "submission_folds.csv", index=False)
    print(f"PREDICT DONE -> {OUT / 'submission_folds.csv'}", flush=True)

# =============================== stage: tune (inner split, never the reported fold graphs) ===============================
def tune_split():
    """Training graphs of fold TUNE_FOLD, split by FAMILY: ~TUNE_HOLDOUT_FRAC of them become the tuning validation set.
    Deterministic (DATA_SEED), identical for every tuning run."""
    pool = [f for f, k in zip(ALL_FILES, FOLD_OF) if k != TUNE_FOLD]
    counts = Counter(family(f.stem) for f in pool)
    fams = sorted(counts); random.Random(DATA_SEED + 7).shuffle(fams)
    held, n = set(), 0
    for fm in fams:
        if n >= TUNE_HOLDOUT_FRAC * len(pool): break
        held.add(fm); n += counts[fm]
    return [f for f in pool if family(f.stem) not in held], [f for f in pool if family(f.stem) in held]

def stage_tune():
    guard_settings()
    done_p = OUT / "tune_result.json"
    if done_p.exists():
        print(f"already finished: {done_p}"); return
    tr, va = tune_split()
    print(f"TUNE inner split of fold {TUNE_FOLD}'s training graphs: train {len(tr)} | tune-validation {len(va)} "
          f"({len(set(family(f.stem) for f in va))} families) | held-out fold {TUNE_FOLD} graphs are NOT used", flush=True)
    res = fit(load_graphs(tr, "train"), load_graphs(va, "valid"), "tune", 100)
    json.dump(res, open(done_p, "w"), indent=2)
    print(f"TUNE DONE -> {done_p}", flush=True)

def stage_tune_report():
    rows = []
    for p in sorted(BASE.glob("out_tune_*/tune_result.json")):
        r = json.load(open(p)); s = r["settings"]
        rows.append(dict(run=p.parent.name, lr=s["LR"], layers=s["N_LAYERS"], hidden=s["HIDDEN"], tau=r["val_tau_final"],
                         ci_lo=r["ci95"][0], ci_hi=r["ci95"][1], tau_last=r["val_tau_last"], best_ep=r["best_epoch"],
                         sec_epoch=r["sec_per_epoch"], gpu_gb=r["peak_gpu_gb"], params=r["params"],
                         cfg_step=r["configs_per_step_mean"], cfg_big=r["configs_per_step_largest"], clipped=r["clipped_frac"]))
    unfinished = [p.name for p in BASE.glob("out_tune_*") if not (p / "tune_result.json").exists()]
    if not rows: print("no finished tuning runs yet", "| unfinished:", unfinished); return
    df = pd.DataFrame(rows).sort_values("tau", ascending=False)
    best = df.tau.max(); ok = df[df.tau >= best - TUNE_TOL]; pick = ok.sort_values("sec_epoch").iloc[0]
    print(df.round(4).to_string(index=False))
    print(f"\nbest tau {best:+.4f} ({df.iloc[0].run}) | within {TUNE_TOL} of best: {ok.run.tolist()}")
    print(f"DECISION RULE -> cheapest run within {TUNE_TOL} of the best: {pick.run} "
          f"(lr {pick.lr:g}, {int(pick.layers)} layers, hidden {int(pick.hidden)}, tau {pick.tau:+.4f}, {pick.sec_epoch:.0f} s/epoch)")
    print("note: compare 'cfg_step'/'cfg_big' too - bigger models give large graphs fewer configs per step")
    if unfinished: print("unfinished runs:", unfinished)
    df.to_csv(BASE / "tune_report.csv", index=False); print(f"saved {BASE / 'tune_report.csv'}")

# =============================== stage: report on 5-fold hyperparameter runs ===============================
def family_boot_ci(deltas, n=5000, seed=0):
    """95% CI of the mean per-graph delta, resampling whole model families (graphs of one family move together)."""
    fams = {}
    for g, d in deltas.items(): fams.setdefault(family(g), []).append(d)
    groups = [np.array(v) for v in fams.values()]; rng = np.random.default_rng(seed); means = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        means.append(np.concatenate([groups[i] for i in pick]).mean())
    return np.percentile(means, [2.5, 97.5])

def stage_cv_report():
    runs = {}
    for d in sorted(BASE.glob(f"out_{REPORT_PREFIX}*")):
        res = [json.load(open(p)) for p in sorted(d.glob("done_fold*.json"))]
        st = json.load(open(d / "run_settings.json")) if (d / "run_settings.json").exists() else {}
        if res: runs[d.name[4:]] = (res, st)
    if not runs: print(f"no finished folds in out_{REPORT_PREFIX}*"); return
    ref = runs.get(REPORT_REF)
    ref_per = {k: v for r in ref[0] for k, v in r["per_graph"].items()} if ref else None
    if ref is None: print(f"reference {REPORT_REF} not found yet - deltas are not shown")
    rows = []
    for name, (res, st) in runs.items():
        per = {k: v for r in res for k, v in r["per_graph"].items()}
        per_last = {k: v for r in res for k, v in r["per_graph_last"].items()}
        fold_tau = [r["val_tau_final"] for r in res]
        row = dict(run=name, lr=st.get("LR"), width=st.get("HIDDEN"), depth=st.get("N_LAYERS"), k=st.get("CONFIGS_PER_GRAPH"),
                   epochs=st.get("EPOCHS"), folds=len(res), graphs=len(per), mean_tau=np.mean(list(per.values())),
                   fold_mean=np.mean(fold_tau), fold_std=np.std(fold_tau, ddof=1) if len(fold_tau) > 1 else np.nan,
                   last_epoch_tau=np.mean(list(per_last.values())),
                   sec_epoch=np.mean([r["sec_per_epoch"] for r in res]), gpu_gb=max(r["peak_gpu_gb"] for r in res),
                   params=res[0]["params"], cfg_step=np.mean([r["configs_per_step_mean"] for r in res]),
                   cfg_big=min(r["configs_per_step_largest"] for r in res))
        if ref_per is not None:
            common = sorted(set(per) & set(ref_per)); dl = {g: per[g] - ref_per[g] for g in common}
            if dl and name != REPORT_REF:
                lo, hi = family_boot_ci(dl); v = np.array(list(dl.values()))
                row.update(delta=v.mean(), ci_lo=lo, ci_hi=hi, better=int((v > 1e-4).sum()), worse=int((v < -1e-4).sum()), paired=len(v))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("mean_tau", ascending=False)
    cols = [c for c in ["run", "lr", "width", "depth", "k", "epochs", "folds", "mean_tau", "fold_mean", "fold_std", "delta", "ci_lo", "ci_hi",
                        "better", "worse", "paired", "last_epoch_tau", "sec_epoch", "gpu_gb", "params", "cfg_step", "cfg_big"] if c in df]
    print(df[cols].round(4).to_string(index=False))
    print(f"\nmean_tau = mean over all held-out graphs (218 when 5 folds are done) | fold_std = spread of the 5 fold scores"
          f"\ndelta = paired per-graph difference vs {REPORT_REF}; ci = 95% family-bootstrap interval; better/worse = number of graphs"
          f"\nrule: prefer a setting only if delta > {TUNE_TOL} and ci_lo > 0; otherwise keep the cheaper one (sec_epoch)"
          f"\nnote: cfg_step/cfg_big = configs per step (bigger models give large graphs fewer configs)")
    incomplete = df[df.folds < K_FOLDS].run.tolist()
    if incomplete: print("incomplete runs (fewer than 5 folds):", incomplete)
    df[cols].to_csv(BASE / f"{REPORT_PREFIX}report.csv", index=False); print(f"saved {BASE / (REPORT_PREFIX + 'report.csv')}")

# =============================== stage: quick check (terminal) ===============================
def stage_check():
    print("settings changed from defaults:", OVERRIDES or "none")
    print(f"model: BASELINE | layout/config raw x{RAW_SCALE} | pad fix {LAYOUT_PAD_FIX} | flag {ADD_CFG_FLAG} | "
          f"aggregation {AGGREGATION} | {N_LAYERS} layers x {HIDDEN} | lr {LR:g}")
    print("\n[1] folds (train + valid, grouped by model family):")
    fc = pd.Series(FOLD_OF).value_counts().sort_index()
    print("    graphs per fold:", fc.to_dict(), "| families:", len(set(family(f.stem) for f in ALL_FILES)))
    fams = pd.DataFrame({"fam": [family(f.stem) for f in ALL_FILES], "fold": FOLD_OF})
    assert fams.groupby("fam").fold.nunique().max() == 1, "a family is split across folds"
    print("    every family sits in exactly one fold: OK")
    tr, va = tune_split()
    assert not set(family(f.stem) for f in tr) & set(family(f.stem) for f in va)
    print(f"    tuning inner split (fold {TUNE_FOLD}'s training graphs): {len(tr)} train / {len(va)} tune-validation, no shared family: OK")
    hdr = pd.DataFrame([dict(f=f, n=npz_header(f)["node_opcode"][0][0]) for f in ALL_FILES]).sort_values("n")
    small = [Path(p) for p in hdr.f.iloc[:12]] + [Path(hdr.f.iloc[-1])]
    print(f"\n[2] loading {len(small)} graphs (12 smallest + largest) ...", flush=True)
    gs = load_graphs(small, "check"); norm = Normalizer(gs[:-1])
    assert np.array_equal(gs[0].cfg(np.array([3, 1, 2])), gs[0].config_feat[[3, 1, 2]]), "cfg order not preserved"
    print("    configs returned in the requested order: OK")
    B = [GraphBatch(g, norm) for g in gs]
    x, op, lay, A, ids = B[0].to("cpu")
    rs = torch.sparse.sum(A, 1).to_dense(); deg = rs[rs > 0]
    print(f"    raw inputs: layout values {lay.min().item():.0f}..{lay.max().item():.0f} | config values "
          f"{gs[0].config_feat.min()}..{gs[0].config_feat.max()} | adjacency rows sum to "
          f"{deg.min().item():.3f}..{deg.max().item():.3f} ({'mean' if AGGREGATION == 'mean' else 'sum'} aggregation)")
    set_seed(); model = Model(norm.n_dim).to(DEVICE)
    sizer = Sizer(model, gs, B, norm)
    print(f"\n[3] model {sum(p.numel() for p in model.parameters()):,} params | memory {sizer.bpp/1e3:.1f} KB per node x config | "
          f"largest graph ({gs[-1].n:,} nodes after pruning) gets {sizer.k(gs[-1])} configs per step")
    s1 = model.eval()(*B[0].to(DEVICE), cfg_tensor(gs[0], np.arange(min(16, gs[0].c)), norm)).detach()
    s2 = model(*B[0].to(DEVICE), cfg_tensor(gs[0], np.arange(min(16, gs[0].c))[::-1].copy(), norm)).detach().flip(0)
    print(f"    finite scores {bool(torch.isfinite(s1).all())} | config scored independently of its list: "
          f"{'OK' if torch.allclose(s1, s2, atol=1e-5) else 'NO'} (max diff {(s1 - s2).abs().max().item():.1e})")
    model.train()
    print("\n[4] learning check: 150 steps on 4 small graphs, tau on UNSEEN configs", flush=True)
    sm = list(range(4)); held = {i: np.sort(np.random.default_rng(i).choice(gs[i].c, min(512, gs[i].c), replace=False)) for i in sm}
    pool = {i: np.setdiff1d(np.arange(gs[i].c), held[i]) for i in sm}
    before = [kendall(score_configs(model, gs[i], B[i], held[i], norm), gs[i].runtime[held[i]]) for i in sm]
    opt, sch = make_optimizer(model, 150); rng = np.random.default_rng(0); losses = []; log = []; t0 = time.time()
    for st in range(150):
        i = sm[st % 4]; k = min(sizer.k(gs[i]), len(pool[i]))
        losses.append(train_step(model, opt, sch, [(i, np.sort(rng.choice(pool[i], k, replace=False)))], gs, B, norm, log))
    after = [kendall(score_configs(model, gs[i], B[i], held[i], norm), gs[i].runtime[held[i]]) for i in sm]
    gn = np.array([r["grad_norm"] for r in log])
    print(f"    loss {np.mean(losses[:10]):.3f} -> {np.mean(losses[-10:]):.3f} | tau {np.round(before, 3)} -> {np.round(after, 3)} "
          f"-> {'LEARNS' if np.mean(after) > np.mean(before) + 0.1 else 'WARNING: little learning'}")
    print(f"    gradient norm before clipping: mean {gn.mean():.2f}, max {gn.max():.2f}, clipped {np.mean(gn > CLIP_NORM):.0%} of steps")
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
    print(f"\n[5] speed: ~{ep_s:.0f} s per epoch ({n_train} train graphs per fold) -> {EPOCHS} epochs ~ {fold_h:.1f} h per fold "
          f"-> {K_FOLDS} folds ~ {K_FOLDS * fold_h:.1f} GPU-hours; one tuning run ~ {0.85 * fold_h:.1f} h (plus ~10 min loading)")
    print("\nCHECK OK")

{"check": stage_check, "train": lambda: stage_train(ARGS.fold), "cv": stage_cv, "predict": stage_predict,
 "tune": stage_tune, "tune_report": stage_tune_report, "cv_report": stage_cv_report}[ARGS.stage]()
