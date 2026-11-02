#!/usr/bin/env python
"""
TpuGraphs layout:xla:default - TGraph-style pipeline (ported from the Kaggle notebook, Parts 1-12),
trained with K-fold cross-validation over train + valid graphs (folds grouped by model family).

Stages:
  --stage check             quick terminal check (small subset, ~5-10 min on GPU)
  --stage train --fold k    train fold k (resumable; exits 3 if the job time ran out -> resubmit)
  --stage predict           average the best FOLDS_KEEP folds on the test set -> out/submission.csv
"""
import os, re, sys, json, math, time, random, zipfile, argparse, warnings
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
COLLECTION = "layout:xla:default"
DATA_DIR = BASE / "data"            # contains npz/layout/nlp/random/{train,valid,test} (+ sample_submission.csv)
OUT = BASE / "out"
SEED = 42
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
# graph + model (Parts 6-7)
ADJ_MODE = "sage_sum"
HIDDEN = 256; N_BLOCKS = 2; OP_EMB = 16; CAT_EMB = 4
SELF_ATTN = True; CROSS_ATTN = True; INST_NORM = True; GRAD_CKPT = True
# training (Parts 8-10)
CONFIGS_PER_GRAPH = 64              # TGraph: 128 random / 64 default collections
GRAPHS_PER_STEP = 1
EPOCHS = 150                        # xla has ~70 graphs (vs 227 nlp): more epochs for a similar number of updates
EVAL_EVERY = 2
GPU_MEM_FRACTION = 0.6
PAIR_MARGIN = 1.0; PAIR_TOL = 0.0; MARGIN_MODE = "fixed"; PAIR_ALPHA = 5.0; PAIR_M_MAX = 1.0
LR = 1e-3; WEIGHT_DECAY = 1e-5; WARMUP_FRAC = 0.05; LR_MIN_FRAC = 0.05; CLIP_NORM = 1.0
USE_AMP = False                     # fp16 mixed precision (faster on V100); off = same as the Kaggle run
# evaluation / inference (Parts 11-12)
VAL_CONFIGS = 1000; FINAL_VAL_CONFIGS = 3000; EVAL_CHUNK = 128; FINAL_TTA = 10; TRAIN_EVAL_GRAPHS = 12
# final model on ALL graphs (train + valid), no validation
FULL_EPOCHS = 300                   # ~same number of optimizer steps as the nlp full model (227 graphs x 100)
FULL_EVAL_EVERY = 10                # print train-graph tau every N epochs (progress only)
PREDICT_WITH = "folds"              # predict stage: "folds" (best FOLDS_KEEP folds) | "full" (all-data model) | "both"

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["check", "train", "predict", "full"])
ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--hours", type=float, default=5.5, help="stop safely before this many hours (job limit 6)")
ap.add_argument("--set", nargs="*", default=[], help="override settings, e.g. --set EPOCHS=100 USE_AMP=True")
ARGS = ap.parse_args()
for kv in ARGS.set:
    k, v = kv.split("=", 1); assert k in globals(), f"unknown setting {k}"
    try: globals()[k] = eval(v, {}, {})
    except Exception: globals()[k] = v
T_START = time.time(); DEADLINE = T_START + ARGS.hours * 3600
OUT.mkdir(exist_ok=True)

def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if DEVICE.type == "cuda" else 0.0
print(f"stage {ARGS.stage} fold {ARGS.fold} | torch {torch.__version__} | {DEVICE} {torch.cuda.get_device_name(0) if GPU_GB else ''} "
      f"{GPU_GB:.1f} GB | overrides {ARGS.set}", flush=True)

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
            pre = np.sort(np.random.default_rng(SEED).choice(C, min(C, 3 * cap), replace=False))
            cfg, rt_all, idx = read_cfg_rows(path, pre), rt[pre], pre
        else:
            cfg, rt_all, idx = read_cfg_int8(path), rt, np.arange(C)
        check_arrays(nf, op, e, ids, cfg, rt_all, True, name)
        keep, rt_k = dedup(cfg, rt_all) if DEDUP else (np.arange(len(rt_all)), rt_all)
        cfg, idx = cfg[keep], idx[keep]
        if cap and len(rt_k) > cap:
            r = np.sort(np.random.default_rng(SEED).choice(len(rt_k), cap, replace=False)); cfg, rt_k, idx = cfg[r], rt_k[r], idx[r]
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
    n = re.sub(r"_batch_size_\d+|_batch_\d+", "", name)                  # nlp: _batch_size_16 | xla: _batch_128
    n = re.sub(r"\.\d+x\d+\.(fp16|fp32|bf16)", "", n)                     # xla: resnet50.4x4.fp16 -> resnet50
    return re.sub(r"_(train|test|inference|eval)$", "", n)

def make_folds(names, k=K_FOLDS):
    fam = pd.Series([family(n) for n in names])
    counts = fam.value_counts()
    rng = random.Random(SEED); names_sorted = sorted(counts.index)            # deterministic: alphabetical, then seeded tie-break
    tie = {f: rng.random() for f in names_sorted}
    order = sorted(names_sorted, key=lambda f: (-counts[f], tie[f]))          # biggest families first, balanced greedily
    load, fold_of = [0] * k, {}
    for f in order:
        j = int(np.argmin(load)); fold_of[f] = j; load[j] += counts[f]
    return np.array([fold_of[f] for f in fam])

ALL_FILES = FILES["train"] + FILES["valid"]
FOLD_OF = make_folds([f.stem for f in ALL_FILES])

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
        self.merge = nn.Linear(2 * H if CROSS_ATTN else H, H); self.act = nn.GELU()
    def forward(self, e, A):
        N, K, H = e.shape
        z = self.norm(e)
        nb = torch.sparse.mm(A, self.f1(z).reshape(N, K * H).to(A.dtype)).reshape(N, K, H).to(z.dtype)
        s = F.normalize(self.f2(torch.cat([z, nb], -1)), dim=-1)
        eta = s * self.se(s) if self.se is not None else s
        if CROSS_ATTN:
            eta = torch.cat([eta, eta * torch.softmax(eta / self.T, dim=1)], -1)
        return e + self.act(self.merge(eta))

class TGraphModel(nn.Module):
    def __init__(self, n_num):
        super().__init__()
        self.cat = nn.Embedding(NUM_CAT, CAT_EMB); self.op = nn.Embedding(128, OP_EMB)
        self.f_in = nn.Sequential(nn.Linear(n_num + OP_EMB + 24 * CAT_EMB, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.blocks = nn.ModuleList([Block(HIDDEN) for _ in range(N_BLOCKS)])
        self.f_out = nn.Linear(HIDDEN, 1)
    def forward(self, x, op, lay, A, ids, cfg):
        N, K = x.shape[0], cfg.shape[0]
        static = torch.cat([x, self.op(op), self.cat(lay).reshape(N, -1)], -1)
        c = torch.zeros(N, K, 18 * CAT_EMB, device=x.device, dtype=static.dtype)
        c[ids] = self.cat(cfg).reshape(K, len(ids), -1).transpose(0, 1).to(c.dtype)
        h = self.f_in(torch.cat([static.unsqueeze(1).expand(N, K, -1), c], -1))
        for blk in self.blocks:
            h = checkpoint(blk, h, A, use_reentrant=False) if (GRAD_CKPT and self.training and torch.is_grad_enabled()) else blk(h, A)
        return self.f_out(h.mean(0)).squeeze(-1)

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

# =============================== stage: train one fold ===============================
def stage_train(fold):
    assert 0 <= fold < K_FOLDS
    tag = f"fold{fold}"; state_p, best_p, done_p = OUT / f"state_{tag}.pt", OUT / f"model_{tag}.pt", OUT / f"done_{tag}.json"
    if done_p.exists():
        print(f"{tag} already finished: {done_p.read_text()}"); return maybe_predict()
    tr_files = [f for f, k in zip(ALL_FILES, FOLD_OF) if k != fold]; va_files = [f for f, k in zip(ALL_FILES, FOLD_OF) if k == fold]
    print(f"{tag}: train {len(tr_files)} graphs | validate {len(va_files)} graphs "
          f"({sorted(set(family(f.stem) for f in va_files))[:6]}...)", flush=True)
    train = load_graphs(tr_files, "train"); valid = load_graphs(va_files, "valid")
    norm = Normalizer(train); TB = [GraphBatch(g, norm) for g in train]; VB = [GraphBatch(g, norm) for g in valid]
    set_seed(SEED + fold); model = TGraphModel(norm.n_dim).to(DEVICE)
    sizer = Sizer(model, train, TB, norm)
    steps_per_epoch = len(make_epoch(train, sizer, np.random.default_rng(0)))
    opt, sched = make_optimizer(model, EPOCHS * steps_per_epoch)
    start, best, best_ep, hist = 1, -2.0, 0, []
    if state_p.exists():
        st = torch.load(state_p, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        if st.get("scaler"): SCALER.load_state_dict(st["scaler"])
        start, best, best_ep, hist = st["epoch"] + 1, st["best"], st["best_ep"], st["hist"]
        print(f"RESUMING {tag} after epoch {st['epoch']} (best val tau {best:.4f} at epoch {best_ep})", flush=True)
    tr_idx = sorted(np.random.default_rng(123).choice(len(train), min(TRAIN_EVAL_GRAPHS, len(train)), replace=False))
    tr_pick = [pick_eval_configs(train[i].runtime, 500) for i in tr_idx]
    print(f"{tag}: {EPOCHS} epochs x {steps_per_epoch} steps | eval every {EVAL_EVERY} | memory {sizer.bpp/1e3:.1f} KB/node-config | AMP {SCALER.is_enabled()}", flush=True)
    t_block, ep_times = time.time(), []
    for ep in range(start, EPOCHS + 1):
        if ep_times and time.time() + 1.3 * np.mean(ep_times[-EVAL_EVERY * 2:]) * EVAL_EVERY > DEADLINE and (ep - 1) % EVAL_EVERY == 0:
            print(f"job time nearly used -> stopping before epoch {ep}; the next job resumes", flush=True); sys.exit(3)
        t0 = time.time(); rng = np.random.default_rng((SEED, fold, ep)); losses = []
        for step in make_epoch(train, sizer, rng):
            losses.append(train_step(model, opt, sched, step, train, TB, norm))
        ep_times.append(time.time() - t0)
        if ep % EVAL_EVERY == 0 or ep == EPOCHS:
            vt, _ = evaluate(model, valid, VB, norm); tt = evaluate(model, [train[i] for i in tr_idx], [TB[i] for i in tr_idx], norm, pick=tr_pick)[0]
            hist.append(dict(epoch=ep, loss=float(np.mean(losses)), val_tau=vt, train_tau=tt, lr=opt.param_groups[0]["lr"],
                             hours=(time.time() - T_START) / 3600))
            flag = ""
            if vt > best:
                best, best_ep, flag = vt, ep, " *best*"
                save_atomic({"model": model.state_dict(), "norm": norm.state(), "epoch": ep, "val_tau": vt}, best_p)
            save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                             scaler=SCALER.state_dict() if SCALER.is_enabled() else None,
                             epoch=ep, best=best, best_ep=best_ep, hist=hist), state_p)
            pd.DataFrame(hist).to_csv(OUT / f"history_{tag}.csv", index=False)
            el = (time.time() - T_START) / 3600
            print(f"{tag} ep {ep:4d} | loss {np.mean(losses):.4f} | val tau {vt:+.4f} | train-graph tau {tt:+.4f} | "
                  f"lr {opt.param_groups[0]['lr']:.1e} | {np.mean(ep_times[-EVAL_EVERY:]):.0f} s/epoch | job {el:.2f} h{flag}", flush=True)
    ck = torch.load(best_p, map_location=DEVICE, weights_only=False); model.load_state_dict(ck["model"])
    vt, per = evaluate(model, valid, VB, norm, FINAL_VAL_CONFIGS, FINAL_TTA); lo, hi = ci95(per)
    res = dict(fold=fold, best_epoch=ck["epoch"], val_tau_final=vt, ci95=[lo, hi], per_graph=per, n_valid=len(valid))
    print(f"\n{tag} best epoch {ck['epoch']} | FINAL val tau ({FINAL_VAL_CONFIGS} configs, {FINAL_TTA} shuffles) {vt:+.4f} "
          f"95% interval {lo:+.3f}..{hi:+.3f}\n" + pd.Series(per).round(4).to_string(), flush=True)
    json.dump(res, open(done_p, "w"), indent=2)
    maybe_predict()

def maybe_predict():
    done = [k for k in range(K_FOLDS) if (OUT / f"done_fold{k}.json").exists()]
    print(f"folds finished: {done} of {K_FOLDS}", flush=True)
    if len(done) == K_FOLDS: stage_predict()

# =============================== stage: predict (Part 12) ===============================
def load_model(path):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    norm = Normalizer(state=ck["norm"]); m = TGraphModel(norm.n_dim).to(DEVICE); m.load_state_dict(ck["model"]); m.eval()
    return m, norm

def stage_predict(mode=None):
    mode = mode or PREDICT_WITH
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
    state_p, model_p = OUT / "state_full.pt", OUT / "model_full.pt"
    if model_p.exists() and (OUT / "done_full.json").exists():
        print("full model already trained"); return stage_predict("full")
    print(f"FULL: training one model on all {len(ALL_FILES)} graphs (train + valid) for {FULL_EPOCHS} epochs, no validation", flush=True)
    allg = load_graphs(ALL_FILES, "all")
    norm = Normalizer(allg); TB = [GraphBatch(g, norm) for g in allg]
    set_seed(SEED); model = TGraphModel(norm.n_dim).to(DEVICE)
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
        t0 = time.time(); rng = np.random.default_rng((SEED, 99, ep)); losses = []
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

# =============================== stage: quick check (terminal) ===============================
def stage_check():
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
    nf = np.concatenate([g.node_feat for g in gs]); rank = (nf[:, 21:27] > 0).sum(1); lay = nf[:, 134:140].astype(np.int64)
    beyond = lay[np.arange(6)[None] >= rank[:, None]]
    print(f"    layout slots beyond tensor rank that are 0: {np.mean(beyond == 0):.2%} (LAYOUT_PAD_FIX={LAYOUT_PAD_FIX}; "
          f"{'OK' if np.mean(beyond == 0) > 0.99 else 'WARNING - set LAYOUT_PAD_FIX=False'})")
    assert np.array_equal(gs[0].cfg(np.array([3, 1, 2])), gs[0].config_feat[[3, 1, 2]]), "cfg order not preserved"
    print("    configs returned in the requested order: OK")
    B = [GraphBatch(g, norm) for g in gs]
    set_seed(); model = TGraphModel(norm.n_dim).to(DEVICE)
    sizer = Sizer(model, gs, B, norm)
    print(f"\n[3] model {sum(p.numel() for p in model.parameters()):,} params | memory {sizer.bpp/1e3:.1f} KB per node x config | "
          f"largest graph ({gs[-1].n:,} nodes after pruning) gets {sizer.k(gs[-1])} configs per step")
    print("\n[4] learning check: 150 steps on 4 small graphs, tau on UNSEEN configs", flush=True)
    sm = list(range(4)); held = {i: np.sort(np.random.default_rng(i).choice(gs[i].c, min(512, gs[i].c), replace=False)) for i in sm}
    pool = {i: np.setdiff1d(np.arange(gs[i].c), held[i]) for i in sm}
    before = [kendall(score_configs(model, gs[i], B[i], held[i], norm), gs[i].runtime[held[i]]) for i in sm]
    opt, sch = make_optimizer(model, 150); rng = np.random.default_rng(0); losses = []; t0 = time.time()
    for st in range(150):
        i = sm[st % 4]; k = min(sizer.k(gs[i]), len(pool[i]))
        losses.append(train_step(model, opt, sch, [(i, np.sort(rng.choice(pool[i], k, replace=False)))], gs, B, norm))
    sec_step = (time.time() - t0) / 150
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
    print(f"\n[5] speed: ~{ep_s:.0f} s per epoch ({n_train} train graphs per fold) -> {EPOCHS} epochs ~ {fold_h:.1f} h per fold "
          f"-> {math.ceil(fold_h / ARGS.hours)} job(s) of {ARGS.hours} h per fold, {K_FOLDS} folds ~ {K_FOLDS * fold_h:.1f} GPU-hours")
    print(f"    (plus ~10 min data loading per job; 2 folds run in parallel)")
    print("\nCHECK OK")

{"check": stage_check, "train": lambda: stage_train(ARGS.fold), "predict": stage_predict, "full": stage_full}[ARGS.stage]()
