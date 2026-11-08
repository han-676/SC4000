"""tile:xla model: early-join GraphSAGE trained with ListMLE (TpuGraphs paper, Sec. 4.4 and Table 8).

    uv run tile_train.py --stage check                  # quick end-to-end test on a few kernels (CPU is fine)
    uv run tile_train.py --stage baselines              # score floors on valid: random, one config column, twin lookup
    uv run tile_train.py --stage train --seed 0         # one model; resumable, exits 3 near --hours so the job resubmits
    uv run tile_train.py --stage predict --base-submission data/sample_submission.csv
                                                        # ensemble every finished seed + twin lookup -> tile rows

Reads the files written by `prepare.py --collections tile:xla` (common.PROCESSED_DIR) and writes to out/tile/
(or out/tile_ablations/<name>/ with --name). Ablation switches (defaults = the full model): --layers 0, --join late,
--loss mse, --no-node-feat, --undirected; see ABLATIONS.md.
Convention: the model gives every config a score, HIGHER = FASTER. Each config is scored on its own (no attention
across configs), so a score never depends on which other configs share the batch.
"""
import argparse
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau

from common import PROCESSED_DIR
from metrics import tile_score

OUT = Path(__file__).parent / "out" / "tile"
ABLATION_OUT = Path(__file__).parent / "out" / "tile_ablations"
N_OPCODES = 128  # opcodes are 0..119


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["check", "baselines", "train", "predict"])
    ap.add_argument("--seed", type=int, default=0)
    # model
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3, help="GraphSAGE layers (0 with --join late ~ the paper's MLP baseline)")
    ap.add_argument("--op-emb", type=int, default=32)
    ap.add_argument("--join", choices=["early", "late"], default="early")
    ap.add_argument("--no-node-feat", action="store_true",
                    help="ablation: drop the node features (nodes get only the opcode embedding)")
    ap.add_argument("--undirected", action="store_true",
                    help="ablation: one mean over all neighbours instead of separate producer and consumer means")
    ap.add_argument("--name", default="", help="run name: outputs go to out/tile_ablations/<name>/ instead of out/tile/")
    # training
    ap.add_argument("--loss", choices=["listmle", "hinge", "mse"], default="listmle")
    ap.add_argument("--topk", type=int, default=0, help="ListMLE: only the first k positions of the true order (0 = all)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-kernels", type=int, default=32)
    ap.add_argument("--configs", type=int, default=64, help="configs sampled per kernel per step")
    ap.add_argument("--fast-frac", type=float, default=0.0, help="share of sampled configs taken from the kernel's fastest 10%%")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of steps with linear warm-up")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--select", choices=["top5", "tau"], default="top5", help="checkpoint metric, on no-twin valid kernels")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=400_000, help="max node x config pairs per forward pass (memory)")
    ap.add_argument("--hours", type=float, default=0, help="stop safely (exit 3) before this many hours; 0 = no limit")
    # predict
    ap.add_argument("--base-submission", type=Path, help="CSV whose tile:xla rows are replaced by our predictions")
    ap.add_argument("--no-lookup", action="store_true", help="predict: ignore twin runtimes, model only")
    ap.add_argument("--hedge-default", action="store_true",
                    help="predict: always submit config 0 (the compiler default) in slot 5 for kernels without a twin")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- data

class Kernel:
    """One kernel: graph tensors (CPU) and its configs. rt = runtime / normaliser (zeros on test)."""

    def __init__(self, name, f):
        self.name = name
        self.x = torch.from_numpy(f["node_feat"])
        self.op = torch.from_numpy(f["node_opcode"].astype(np.int64))
        self.edge = torch.from_numpy(f["edge_index"].astype(np.int64))  # [consumer, producer]
        self.cfg = torch.from_numpy(f["config_feat"])
        self.rt = f["config_runtime"]
        self.idx = f["config_idx"]
        self.twin = f["twin_runtime"] if "twin_runtime" in f.files else None
        self.has_twin = bool(f["has_twin"]) if "has_twin" in f.files else False
        self.order = None  # fastest-first config order, set for train kernels

    n = property(lambda self: len(self.op))
    c = property(lambda self: len(self.rt))


def load_split(split, limit=None):
    """Kernels of one split; `limit` keeps an evenly spaced subset (quick checks)."""
    paths = sorted(PROCESSED_DIR.joinpath("tile", "xla", split).glob("*.npz"))
    if not paths:
        sys.exit(f"no processed tile files for {split} in {PROCESSED_DIR}; run: prepare.py --collections tile:xla")
    if limit and limit < len(paths):
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, limit).round().astype(int)]
    t0, out = time.time(), []
    for p in paths:
        with np.load(p) as f:
            out.append(Kernel(p.stem, f))
    print(f"loaded {split}: {len(out)} kernels, {sum(k.c for k in out):,} configs ({time.time() - t0:.0f} s)", flush=True)
    return out


class GraphBatch:
    """Several kernels as one disjoint graph; batch[v] = which kernel node v belongs to."""

    def __init__(self, kernels, device):
        sizes = [k.n for k in kernels]
        offsets = np.cumsum([0] + sizes[:-1])
        edge = torch.cat([k.edge + int(o) for k, o in zip(kernels, offsets)]).to(device)
        self.dst, self.src = edge[:, 0], edge[:, 1]  # data flows producer (src) -> consumer (dst)
        self.x = torch.cat([k.x for k in kernels]).to(device)
        self.op = torch.cat([k.op for k in kernels]).to(device)
        self.batch = torch.repeat_interleave(torch.arange(len(kernels)), torch.tensor(sizes)).to(device)
        n = len(self.op)
        deg_in, deg_out = torch.bincount(self.dst, minlength=n), torch.bincount(self.src, minlength=n)
        self.deg_in, self.deg_out = deg_in.clamp(min=1), deg_out.clamp(min=1)
        self.deg_all = (deg_in + deg_out).clamp(min=1)  # all neighbours, for --undirected
        self.n_nodes = torch.tensor(sizes, device=device)
        self.n_graphs = len(kernels)


def config_batch(kernels, rows, device):
    """Padded configs (B, K, F), runtimes (B, K) and mask for the chosen rows of each kernel."""
    K = max(len(r) for r in rows)
    cfg = torch.zeros(len(kernels), K, kernels[0].cfg.shape[1])
    rt = torch.ones(len(kernels), K, dtype=torch.float64)
    mask = torch.zeros(len(kernels), K, dtype=torch.bool)
    for b, (k, r) in enumerate(zip(kernels, rows)):
        cfg[b, :len(r)] = k.cfg[torch.as_tensor(r)]
        rt[b, :len(r)] = torch.from_numpy(k.rt[r])
        mask[b, :len(r)] = True
    return cfg.to(device), rt.to(device), mask.to(device)


# ---------------------------------------------------------------- model

def mlp(n_in, n_out):
    return nn.Sequential(nn.Linear(n_in, n_out), nn.GELU(), nn.Linear(n_out, n_out), nn.GELU())


def per_node(t, like):
    """Reshape a per-node vector (N,) so it broadcasts against `like` (N, K, H)."""
    return t.view(-1, *([1] * (like.dim() - 1))).to(like.dtype)


class SageLayer(nn.Module):
    """h <- h + MLP([h, mean of producers, mean of consumers]), pre-LayerNorm, separately for every config.
    directed=False (ablation): h <- h + MLP([h, mean of all neighbours]), edge direction ignored."""

    def __init__(self, hidden, directed=True):
        super().__init__()
        self.directed = directed
        self.norm = nn.LayerNorm(hidden)
        n_in = (3 if directed else 2) * hidden
        self.mlp = nn.Sequential(nn.Linear(n_in, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden))

    def forward(self, h, g):
        z = self.norm(h)
        if not self.directed:
            m_all = torch.zeros_like(z).index_add_(0, g.dst, z[g.src]).index_add_(0, g.src, z[g.dst])
            return h + self.mlp(torch.cat([z, m_all / per_node(g.deg_all, z)], -1))
        m_in = torch.zeros_like(z).index_add_(0, g.dst, z[g.src]) / per_node(g.deg_in, z)
        m_out = torch.zeros_like(z).index_add_(0, g.src, z[g.dst]) / per_node(g.deg_out, z)
        return h + self.mlp(torch.cat([z, m_in, m_out], -1))


class TileModel(nn.Module):
    """early join: the config vector is joined onto every node before message passing (paper: EarlySAGE).
    late join: message passing on the graph alone, config appended after pooling (paper: LateSAGE).
    node_feat=False / directed=False are ablations (defaults = full model; old checkpoints load with the defaults)."""

    def __init__(self, n_node, n_cfg, hidden=128, layers=3, op_emb=32, join="early", node_feat=True, directed=True):
        super().__init__()
        self.hparams = dict(n_node=n_node, n_cfg=n_cfg, hidden=hidden, layers=layers, op_emb=op_emb, join=join,
                            node_feat=node_feat, directed=directed)
        self.join = join
        self.node_feat = node_feat
        self.op = nn.Embedding(N_OPCODES, op_emb)
        self.node_in = mlp((n_node if node_feat else 0) + op_emb, hidden)
        self.cfg_in = mlp(n_cfg, hidden)
        self.join_in = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU()) if join == "early" else None
        self.layers = nn.ModuleList(SageLayer(hidden, directed) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)
        head_in = 2 * hidden + (hidden if join == "late" else 0)
        self.head = nn.Sequential(nn.Linear(head_in, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, g, cfg):
        """g: GraphBatch of B kernels, cfg: (B, K, n_cfg) -> scores (B, K), higher = faster."""
        K = cfg.shape[1]
        op = self.op(g.op)
        v = self.node_in(torch.cat([g.x, op], -1) if self.node_feat else op)  # (N, H)
        c = self.cfg_in(cfg)  # (B, K, H)
        if self.join == "early":
            h = self.join_in(torch.cat([v.unsqueeze(1).expand(-1, K, -1), c[g.batch]], -1))  # (N, K, H)
        else:
            h = v.unsqueeze(1)  # (N, 1, H)
        for layer in self.layers:
            h = layer(h, g)
        h = self.norm(h)
        mean = h.new_zeros((g.n_graphs,) + h.shape[1:]).index_add_(0, g.batch, h) / per_node(g.n_nodes, h)
        idx = g.batch.view(-1, *([1] * (h.dim() - 1))).expand_as(h)
        mx = h.new_full((g.n_graphs,) + h.shape[1:], float("-inf")).scatter_reduce(0, idx, h, "amax")
        pooled = torch.cat([mean, mx], -1)  # (B, K or 1, 2H)
        if self.join == "late":
            pooled = torch.cat([pooled.expand(-1, K, -1), c], -1)
        return self.head(pooled).squeeze(-1)


def build_model(args, kernel):
    return TileModel(kernel.x.shape[1], kernel.cfg.shape[1], args.hidden, args.layers, args.op_emb, args.join,
                     node_feat=not args.no_node_feat, directed=not args.undirected)


def out_dir(args):
    """out/tile/ for the main model, out/tile_ablations/<name>/ for a named (ablation) run."""
    return ABLATION_OUT / args.name if args.name else OUT


# ---------------------------------------------------------------- losses (s: scores, rt: runtimes, mask: real configs)

def listmle_loss(s, rt, mask, topk=0):
    """-log P(true fastest-first order) under a Plackett-Luce model of the scores, averaged per position."""
    order = rt.masked_fill(~mask, float("inf")).argsort(dim=1)  # fastest first, padding last
    s = s.masked_fill(~mask, -1e4).gather(1, order)
    m = mask.gather(1, order).to(s.dtype)
    lse = torch.logcumsumexp(s.flip(1), 1).flip(1)  # log sum_{j >= i} exp(s_j)
    term = (lse - s) * m
    if topk:
        term, m = term[:, :topk], m[:, :topk]
    return (term.sum(1) / m.sum(1).clamp(min=1)).mean()


def hinge_loss(s, rt, mask, margin=1.0):
    """Every pair where config i is faster than j should have s_i >= s_j + margin."""
    faster = (rt[:, :, None] < rt[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    loss = F.relu(margin - (s[:, :, None] - s[:, None, :]))
    return (loss * faster).sum() / faster.sum().clamp(min=1)


def mse_loss(s, rt, mask):
    """Regression on -log runtime, z-scored within each kernel's sampled configs."""
    m = mask.to(s.dtype)
    lt = torch.log(torch.where(mask, rt, torch.ones_like(rt))).to(s.dtype)
    mu = (lt * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)
    sd = (((lt - mu) ** 2 * m).sum(1, keepdim=True) / m.sum(1, keepdim=True)).sqrt().clamp(min=1e-6)
    return (((s + (lt - mu) / sd) ** 2) * m).sum() / m.sum()


LOSSES = {"listmle": listmle_loss, "hinge": hinge_loss, "mse": mse_loss}


def make_loss(args):
    return partial(listmle_loss, topk=args.topk) if args.loss == "listmle" else LOSSES[args.loss]


# ---------------------------------------------------------------- training

def sample_rows(k, n, fast_frac, rng):
    """n config rows of kernel k (all if it has fewer); optionally part of them from its fastest 10%."""
    if k.c <= n:
        return np.arange(k.c)
    n_fast = int(round(n * fast_frac))
    if not n_fast:
        return np.sort(rng.choice(k.c, n, replace=False))
    fast = rng.choice(k.order[:max(n_fast, math.ceil(0.1 * k.c))], n_fast, replace=False)
    rest = rng.choice(np.setdiff1d(np.arange(k.c), fast), n - n_fast, replace=False)
    return np.sort(np.concatenate([fast, rest]))


def epoch_steps(train, args, rng):
    """Shuffled batches of kernels with their sampled rows (fewer configs if a batch has very many nodes)."""
    perm = rng.permutation(len(train))
    for i in range(0, len(perm), args.batch_kernels):
        ks = [train[j] for j in perm[i:i + args.batch_kernels]]
        n_cfg = max(2, min(args.configs, args.pairs // sum(k.n for k in ks)))
        yield ks, [sample_rows(k, n_cfg, args.fast_frac, rng) for k in ks]


def make_optimizer(model, args, total_steps):
    decay = [p for n, p in model.named_parameters() if not n.endswith(".bias")]
    no_decay = [p for n, p in model.named_parameters() if n.endswith(".bias")]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    warm = max(1, int(args.warmup * total_steps))

    def factor(step):  # linear warm-up, then cosine down to 5% of lr
        if step < warm:
            return (step + 1) / warm
        p = min(1.0, (step - warm) / max(1, total_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def train_step(model, opt, sched, ks, rows, args, loss_fn):
    g = GraphBatch(ks, args.device)
    cfg, rt, mask = config_batch(ks, rows, args.device)
    loss = loss_fn(model(g, cfg), rt, mask)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), args.clip)
    opt.step()
    sched.step()
    return loss.item()


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def score_kernel(model, k, args):
    """Scores of ALL configs of one kernel, in chunks that fit --pairs."""
    model.eval()
    g = GraphBatch([k], args.device)
    chunk = max(1, args.pairs // k.n)
    out = [model(g, k.cfg[s:s + chunk].unsqueeze(0).to(args.device))[0].float().cpu() for s in range(0, k.c, chunk)]
    return torch.cat(out).numpy()


def kendall(s, rt):
    tau = kendalltau(-s, rt)[0]
    return float(tau) if np.isfinite(tau) else 0.0


def rank_configs(s, twin=None, default_row=None):
    """Fastest-first order: configs with a measured twin runtime first (by that runtime), then the rest by score.
    default_row: config 0 is the compiler's default (its runtime is the normaliser, near-best in most kernels);
    if given and the kernel has no twin, it takes slot 5 unless the model already has it in its top 5."""
    if twin is not None and np.isfinite(twin).any():
        known = np.isfinite(twin)
        return np.lexsort((np.where(known, twin, -s), ~known))
    order = np.argsort(-s, kind="stable")
    if default_row is not None and default_row not in order[:5]:
        order = np.concatenate([order[:4], [default_row], order[4:][order[4:] != default_row]])
    return order


def default_row(k):
    rows = np.flatnonzero(k.idx == 0)
    return int(rows[0]) if len(rows) else None


def score_table(kernels, scores, lookup=False, hedge=False):
    rows = []
    for k, s in zip(kernels, scores):
        order = rank_configs(s, k.twin if lookup else None, default_row(k) if hedge else None)
        rows.append(dict(graph=k.name, has_twin=k.has_twin, top5=tile_score(k.rt, order), tau=kendall(s, k.rt)))
    return pd.DataFrame(rows)


def summarise(df):
    """Kaggle tile score (mean top-5 score) and Kendall tau, on all kernels and on kernels without a train twin."""
    nt = df[~df.has_twin]
    return dict(top5=df.top5.mean(), top5_notwin=nt.top5.mean(), tau=df.tau.mean(), tau_notwin=nt.tau.mean())


def hedged_top5(kernels, scores):
    """Valid top-5 score when config 0 (the compiler default) always fills slot 5."""
    return score_table(kernels, scores, hedge=True).top5.mean()


def evaluate(model, kernels, args):
    """Model-only scores and per-kernel table (no twin lookup, no default hedge)."""
    scores = [score_kernel(model, k, args) for k in kernels]
    return scores, score_table(kernels, scores)


# ---------------------------------------------------------------- stages

def stage_train(args):
    out = out_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"seed{args.seed}"
    state_p, best_p, done_p = out / f"state_{tag}.pt", out / f"model_{tag}.pt", out / f"done_{tag}.json"
    if done_p.exists():
        print(f"{tag} already finished: {done_p.read_text()}")
        return
    deadline = time.time() + args.hours * 3600 if args.hours else math.inf
    train = [k for k in load_split("train") if k.c >= 2]  # a single config teaches no ranking
    for k in train:
        k.order = np.argsort(k.rt, kind="stable")
    valid = load_split("valid")

    set_seed(args.seed)
    model = build_model(args, train[0]).to(args.device)
    steps = math.ceil(len(train) / args.batch_kernels)
    opt, sched = make_optimizer(model, args, args.epochs * steps)
    loss_fn = make_loss(args)
    start, best, hist = 1, -math.inf, []
    if state_p.exists():
        st = torch.load(state_p, map_location=args.device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, best, hist = st["epoch"] + 1, st["best"], st["hist"]
        print(f"RESUMING {tag} after epoch {st['epoch']} (best no-twin {args.select} {best:.4f})", flush=True)
    print(f"{tag}: {len(train)} train kernels, {steps} steps/epoch x {args.epochs} epochs | {args.device} | "
          f"{sum(p.numel() for p in model.parameters()):,} params\nsettings: {vars(args)}", flush=True)

    ep_times = []
    for ep in range(start, args.epochs + 1):
        if ep_times and time.time() + 1.5 * max(ep_times[-3:]) > deadline:
            print(f"time limit near -> stopping before epoch {ep}; the next job resumes", flush=True)
            sys.exit(3)
        t0 = time.time()
        model.train()
        rng = np.random.default_rng((args.seed, ep))
        losses = [train_step(model, opt, sched, ks, rows, args, loss_fn) for ks, rows in epoch_steps(train, args, rng)]
        line = f"{tag} ep {ep:3d} | loss {np.mean(losses):.4f} | lr {sched.get_last_lr()[0]:.1e}"
        if ep % args.eval_every == 0 or ep == args.epochs:
            scores, table = evaluate(model, valid, args)
            m = summarise(table)
            m["top5_with_default"] = hedged_top5(valid, scores)
            hist.append(dict(epoch=ep, loss=float(np.mean(losses)), **m))
            line += (f" | valid top5 {m['top5']:.4f} (no-twin {m['top5_notwin']:.4f}, +default {m['top5_with_default']:.4f})"
                     f" | tau {m['tau']:.4f} (no-twin {m['tau_notwin']:.4f})")
            if m[f"{args.select}_notwin"] > best:
                best = m[f"{args.select}_notwin"]
                line += " *best*"
                save_atomic({"model": model.state_dict(), "hparams": model.hparams, "epoch": ep, "valid": m,
                             "args": {k: str(v) for k, v in vars(args).items()}}, best_p)
            pd.DataFrame(hist).to_csv(out / f"history_{tag}.csv", index=False)
        save_atomic(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         epoch=ep, best=best, hist=hist), state_p)
        ep_times.append(time.time() - t0)
        print(f"{line} | {ep_times[-1]:.0f} s", flush=True)

    ck = torch.load(best_p, map_location=args.device, weights_only=False)
    model.load_state_dict(ck["model"])
    table = evaluate(model, valid, args)[1]
    table.to_csv(out / f"valid_{tag}.csv", index=False)
    res = dict(seed=args.seed, best_epoch=ck["epoch"], valid=summarise(table))
    done_p.write_text(json.dumps(res, indent=2))
    print(f"\n{tag} DONE | best epoch {ck['epoch']} | valid {json.dumps(res['valid'])}", flush=True)


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = TileModel(**ck["hparams"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def ensemble_scores(models, k, args):
    """Mean of the models' scores, each z-scored within the kernel so no model dominates."""
    total = np.zeros(k.c)
    for m in models:
        s = score_kernel(m, k, args)
        total += (s - s.mean()) / (s.std() + 1e-12)
    return total / len(models)


def stage_predict(args):
    out = out_dir(args)
    paths = sorted(out.glob("model_seed*.pt"))
    if not paths:
        sys.exit(f"no trained models in {out}; run --stage train first")
    loaded = [load_model(p, args.device) for p in paths]
    models = [m for m, _ in loaded]
    for p, (_, ck) in zip(paths, loaded):
        print(f"{p.name}: epoch {ck['epoch']}, valid top5 {ck['valid']['top5']:.4f} (no-twin {ck['valid']['top5_notwin']:.4f})")

    valid = load_split("valid")
    vs = [ensemble_scores(models, k, args) for k in valid]
    zero = [np.zeros(k.c) for k in valid]  # all ties -> file order: configs 0-4, the sample submission
    report = pd.DataFrame({"configs 0-4 (sample submission)": summarise(score_table(valid, zero)),
                           f"ensemble of {len(models)}": summarise(score_table(valid, vs)),
                           "ensemble + default in slot 5": summarise(score_table(valid, vs, hedge=True)),
                           "ensemble + twin lookup": summarise(score_table(valid, vs, lookup=True)),
                           "ensemble + twin lookup + default": summarise(score_table(valid, vs, True, True))}).T
    print("valid:\n" + report.round(4).to_string(), flush=True)

    lookup = not args.no_lookup
    test = load_split("test")
    preds = {}
    for k in test:
        order = rank_configs(ensemble_scores(models, k, args), k.twin if lookup else None,
                             default_row(k) if args.hedge_default else None)
        preds[f"tile:xla:{k.name}"] = ";".join(map(str, k.idx[order[:5]]))
    pred_p = out / "tile_predictions.csv"
    pd.DataFrame({"ID": list(preds), "TopConfigs": list(preds.values())}).to_csv(pred_p, index=False)
    print(f"{len(preds)} test kernels -> {pred_p} (twin lookup {'on' if lookup else 'off'}, "
          f"{sum(k.has_twin for k in test)} kernels have a twin; default in slot 5 {'on' if args.hedge_default else 'off'})")

    if args.base_submission:
        sub = pd.read_csv(args.base_submission)
        rows = sub.ID.str.startswith("tile:xla:")
        missing = set(sub.ID[rows]) - set(preds)
        if missing:
            sys.exit(f"{len(missing)} tile IDs in {args.base_submission} have no prediction, e.g. {next(iter(missing))}")
        sub.loc[rows, "TopConfigs"] = sub.loc[rows, "ID"].map(preds)
        out_p = out / "submission_with_tile.csv"
        sub.to_csv(out_p, index=False)
        print(f"replaced {rows.sum()} tile rows of {len(sub)} in {args.base_submission} -> {out_p}")


def config_column_names():
    """Names of the config_feat columns kept by prepare.py (kernel / output / input tile, 6 dims + sum + product)."""
    with np.load(PROCESSED_DIR / "stats_tile.npz") as st:
        keep = st["cfg_keep"]
    parts = ["d0", "d1", "d2", "d3", "d4", "d5", "sum", "prod"]
    return [f"{['kernel', 'output', 'input'][j // 8]}_{parts[j % 8]}" for j in keep]


def stage_baselines(args):
    valid = load_split("valid")
    rng = np.random.default_rng(0)
    res = {"configs 0-4 in file order (sample submission)": summarise(score_table(valid, [np.zeros(k.c) for k in valid]))}
    draws = [summarise(score_table(valid, [rng.random(k.c) for k in valid])) for _ in range(20)]
    res["random (mean of 20 draws)"] = pd.DataFrame(draws).mean().to_dict()
    res["random + default in slot 5"] = pd.DataFrame(
        [summarise(score_table(valid, [rng.random(k.c) for k in valid], hedge=True)) for _ in range(20)]).mean().to_dict()
    single = {}
    for j, name in enumerate(config_column_names()):
        for sign, word in ((1, "large"), (-1, "small")):  # tiny noise breaks ties randomly instead of by file order
            scores = [sign * k.cfg[:, j].numpy() + 1e-6 * rng.random(k.c) for k in valid]
            single[f"{name} {word} = fast"] = summarise(score_table(valid, scores))
    for name in sorted(single, key=lambda n: -single[n]["top5_notwin"])[:3]:
        res[f"one column: {name}"] = single[name]
    print("valid baselines (one-column rules are picked on valid, so they are optimistic):")
    print(pd.DataFrame(res).T.round(4).to_string())

    twins = [k for k in valid if k.has_twin]
    tw = [tile_score(k.rt, rank_configs(np.zeros(k.c), k.twin)) for k in twins]
    print(f"\ntwin lookup on the {len(twins)} valid kernels with an identical train kernel: top5 {np.mean(tw):.4f}")
    print(f"configs per valid kernel: min {min(k.c for k in valid)}, "
          f"kernels with <= 5 configs (always score 1.0): {sum(k.c <= 5 for k in valid)}")


def stage_check(args):
    print("[1] losses on a toy list (config 0 fastest)")
    rt = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    mask = torch.ones(1, 4, dtype=torch.bool)
    good, bad = torch.tensor([[3.0, 2.0, 1.0, 0.0]]), torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    rt_pad = torch.cat([rt, torch.ones(1, 2, dtype=torch.float64)], 1)
    mask_pad = torch.cat([mask, torch.zeros(1, 2, dtype=torch.bool)], 1)
    good_pad = torch.cat([good, torch.randn(1, 2)], 1)
    for name, fn in LOSSES.items():
        lg, lb, lp = fn(good, rt, mask).item(), fn(bad, rt, mask).item(), fn(good_pad, rt_pad, mask_pad).item()
        print(f"    {name:8s} right order {lg:.3f} < reversed {lb:.3f} | with padding {lp:.3f}")
        assert lg < lb and abs(lg - lp) < 1e-5, f"{name} loss is wrong"

    train = [k for k in load_split("train", limit=300) if k.c >= 2]
    for k in train:
        k.order = np.argsort(k.rt, kind="stable")
    valid = load_split("valid", limit=60)
    set_seed(args.seed)
    model = build_model(args, train[0]).to(args.device)
    print(f"\n[2] model: {sum(p.numel() for p in model.parameters()):,} params, join={args.join}, layers={args.layers}, "
          f"loss={args.loss}, node features={'off' if args.no_node_feat else 'on'}, "
          f"messages={'undirected' if args.undirected else 'directed'}")
    model.eval()
    ks = train[:3]
    rows = [np.arange(min(16, k.c)) for k in ks]
    with torch.no_grad():
        cfg, _, mask = config_batch(ks, rows, args.device)
        together = model(GraphBatch(ks, args.device), cfg)[mask].cpu()
        alone = torch.cat([torch.from_numpy(score_kernel(model, k, args)[:len(r)]) for k, r in zip(ks, rows)])
        single = model(GraphBatch(ks[:1], args.device), ks[0].cfg[:1].unsqueeze(0).to(args.device))[0, 0].item()
    print(f"    same scores alone vs batched with other kernels: max diff {(together - alone).abs().max():.2e} | "
          f"one config scored alone {single:+.5f} vs in its list {alone[0]:+.5f}")
    assert torch.allclose(together, alone, atol=1e-4) and abs(single - alone[0].item()) < 1e-4, "batching changes scores"

    print("\n[3] learning: 150 steps on 300 train kernels, scored on 60 unseen valid kernels")
    before = summarise(evaluate(model, valid, args)[1])
    opt, sched = make_optimizer(model, args, 150)
    loss_fn, rng, losses, t0 = make_loss(args), np.random.default_rng(0), [], time.time()
    model.train()
    while len(losses) < 150:
        for ks, rows in epoch_steps(train, args, rng):
            losses.append(train_step(model, opt, sched, ks, rows, args, loss_fn))
            if len(losses) == 150:
                break
    sec_step = (time.time() - t0) / 150
    t0 = time.time()
    scores, table = evaluate(model, valid, args)
    after = summarise(table)
    sec_eval = (time.time() - t0) / sum(k.c for k in valid)
    files_order = score_table(valid, [np.zeros(k.c) for k in valid]).top5.mean()
    print(f"    loss {np.mean(losses[:10]):.3f} -> {np.mean(losses[-10:]):.3f}")
    print(f"    valid top5 {before['top5']:.4f} -> {after['top5']:.4f} (+default in slot 5: "
          f"{hedged_top5(valid, scores):.4f}; configs 0-4: {files_order:.4f}) | tau {before['tau']:.4f} -> "
          f"{after['tau']:.4f} -> {'LEARNS' if after['tau'] > before['tau'] + 0.1 else 'WARNING: little learning'}")

    n_steps = math.ceil(5639 / args.batch_kernels)  # 5,709 train kernels minus 70 with a single config
    ep_s = n_steps * sec_step + sec_eval * 1_042_735 / args.eval_every  # valid has 1,042,735 configs
    print(f"\n[4] speed on {args.device}: {sec_step:.2f} s/step -> ~{ep_s / 60:.1f} min per epoch (with valid every "
          f"{args.eval_every}) -> {args.epochs} epochs ~ {args.epochs * ep_s / 3600:.1f} h, plus ~2 min loading")
    print("\nCHECK OK")


def main():
    args = parse_args()
    if "SLURM_CPUS_PER_TASK" in os.environ:
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))
    {"check": stage_check, "baselines": stage_baselines, "train": stage_train, "predict": stage_predict}[args.stage](args)


if __name__ == "__main__":
    main()
