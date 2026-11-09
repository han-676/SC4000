"""Recompute the tile:xla predictions from the saved checkpoints and compare them with the saved tile_predictions.csv.

    python recompute_predictions.py                     # on a GPU; see recompute_job.sh for TC1
    python recompute_predictions.py --device cpu        # the same check on CPU
    python recompute_predictions.py --limit 20 --repeats 2 --device cpu --out-dir /tmp/x     # quick test of the script

Scores with the same code as `tile_train.py --stage predict`, but only reads the checkpoints and saved predictions:
it never writes tile_predictions.csv or submission_with_tile.csv. Writes, in --out-dir (default out/tile/):
    predict_recomputed_<device>.txt          the report (also printed)
    predict_recomputed_<device>.csv          the valid table
    predict_recomputed_<device>_preds.csv    per test kernel: recomputed top 5 next to the saved top 5

--repeats scores the test kernels again on the same device: rows that change between passes show how much of the
mismatch with the saved file this device produces against itself.
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import tile_train as T
from common import PROCESSED_DIR

N_NODE_FEATURES, N_CONFIG_FEATURES = 140, 24
CONFIG_PARTS = ["d0", "d1", "d2", "d3", "d4", "d5", "sum", "prod"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=2, help="scoring passes over the test kernels (2 = one repeat)")
    ap.add_argument("--limit", type=int, default=None, help="evenly spaced subset of kernels, to test this script")
    ap.add_argument("--saved", type=Path, default=T.OUT / "tile_predictions.csv", help="predictions to compare against")
    ap.add_argument("--out-dir", type=Path, default=T.OUT)
    return ap.parse_args()


def device_name(device):
    if device.startswith("cuda"):
        return f"{torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})"
    return "CPU"


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def fingerprint():
    """Same line as ABLATIONS.md, to confirm this machine has the same processed data."""
    with np.load(PROCESSED_DIR / "stats_tile.npz") as st:
        parts = [f"{key}={len(st[key])}/{st[key].sum():.4f}" for key in ("node_keep", "node_mean", "cfg_keep", "cfg_mean")]
    root = PROCESSED_DIR / "tile" / "xla"
    parts += [f"{split}={len(list((root / split).glob('*.npz')))}" for split in ("train", "valid", "test")]
    return " ".join(parts)


def dropped_config_columns():
    with np.load(PROCESSED_DIR / "stats_tile.npz") as st:
        keep = set(st["cfg_keep"].tolist())
    return [f"{['kernel', 'output', 'input'][j // 8]}_{CONFIG_PARTS[j % 8]}" for j in range(N_CONFIG_FEATURES) if j not in keep]


def top5(k, scores, lookup, hedge):
    order = T.rank_configs(scores, k.twin if lookup else None, T.default_row(k) if hedge else None)
    return ";".join(map(str, k.idx[order[:5]]))


def same_set(a, b):
    return set(a.split(";")) == set(b.split(";"))


def main():
    opts = parse_args()
    if opts.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("no GPU visible: run this through recompute_job.sh, or pass --device cpu")
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"predict_recomputed_{opts.device.split(':')[0]}"
    txt = open(opts.out_dir / f"{tag}.txt", "w", encoding="utf-8")

    def log(line=""):
        print(line, flush=True)
        txt.write(f"{line}\n")
        txt.flush()

    t0 = time.time()
    args = T.parse_args(["--stage", "predict", "--device", opts.device])
    paths = sorted(T.OUT.glob("model_seed*.pt"))
    if not paths:
        sys.exit(f"no checkpoints in {T.OUT}")
    models = [T.load_model(p, opts.device)[0] for p in paths]
    saved = pd.read_csv(opts.saved, dtype=str).set_index("ID").TopConfigs

    log(f"Recomputed on {device_name(opts.device)} from {[p.name for p in paths]}")
    log(f"torch {torch.__version__}, numpy {np.__version__}, python {sys.version.split()[0]}")
    for p in paths:
        log(f"md5 {p.name}: {md5(p)}")
    with np.load(PROCESSED_DIR / "stats_tile.npz") as st:
        log(f"features kept: node {len(st['node_keep'])}/{N_NODE_FEATURES}, config {len(st['cfg_keep'])}/{N_CONFIG_FEATURES}")
    log(f"constant config columns dropped: {dropped_config_columns()}")
    log(f"FINGERPRINT {fingerprint()}")
    if opts.limit:
        log(f"LIMITED RUN: {opts.limit} kernels per split, not comparable with a full run")
    log()

    valid = T.load_split("valid", limit=opts.limit)
    vs = [T.ensemble_scores(models, k, args) for k in valid]
    zero = [np.zeros(k.c) for k in valid]  # all ties -> file order: configs 0-4, the sample submission
    report = pd.DataFrame({"configs 0-4 (sample submission)": T.summarise(T.score_table(valid, zero)),
                           f"ensemble of {len(models)}": T.summarise(T.score_table(valid, vs)),
                           "ensemble + default in slot 5": T.summarise(T.score_table(valid, vs, hedge=True)),
                           "ensemble + twin lookup": T.summarise(T.score_table(valid, vs, lookup=True)),
                           "ensemble + twin lookup + default": T.summarise(T.score_table(valid, vs, True, True))}).T
    report.index.name = "method"
    report.to_csv(opts.out_dir / f"{tag}.csv")
    log(f"valid ({len(valid)} kernels, {sum(not k.has_twin for k in valid)} without a train twin):")
    log(report.round(4).to_string())
    log("note: tau is computed from the ensemble scores, so twin lookup and the default slot do not change it.")
    log(f"valid done in {time.time() - t0:.0f} s")
    log()

    test = T.load_split("test", limit=opts.limit)
    log(f"test kernels: {len(test)}, with a twin: {sum(k.has_twin for k in test)}")
    missing = [k.name for k in test if f"tile:xla:{k.name}" not in saved.index]
    if missing:
        sys.exit(f"{len(missing)} test kernels are not in {opts.saved}, e.g. {missing[0]}")
    wanted = [saved[f"tile:xla:{k.name}"] for k in test]
    scores = [T.ensemble_scores(models, k, args) for k in test]

    log(f"match with the saved {opts.saved.name} (same 5 configs in the same order / same set of 5):")
    final = None
    for lookup in (True, False):
        for hedge in (True, False):
            rows = [top5(k, s, lookup, hedge) for k, s in zip(test, scores)]
            exact = sum(a == b for a, b in zip(rows, wanted))
            as_set = sum(same_set(a, b) for a, b in zip(rows, wanted))
            log(f"  twin lookup {'on ' if lookup else 'off'} | default in slot 5 {'on ' if hedge else 'off'}: "
                f"{exact}/{len(test)} exact, {as_set}/{len(test)} same set")
            if lookup and hedge:
                final = rows

    wrong = [k for k, a, b in zip(test, final, wanted) if a != b]
    log(f"rows that differ (twin lookup on, default on): {len(wrong)}, "
        f"{sum(k.has_twin for k in wrong)} with a twin, {sum(not k.has_twin for k in wrong)} without")
    pd.DataFrame({"ID": [f"tile:xla:{k.name}" for k in test], "has_twin": [k.has_twin for k in test],
                  "TopConfigs": final, "saved": wanted,
                  "exact": [a == b for a, b in zip(final, wanted)]}).to_csv(opts.out_dir / f"{tag}_preds.csv", index=False)

    for n in range(2, opts.repeats + 1):
        again = [top5(k, T.ensemble_scores(models, k, args), True, True) for k in test]
        changed = sum(a != b for a, b in zip(final, again))
        exact = sum(a == b for a, b in zip(again, wanted))
        log(f"repeat pass {n} on the same device: {changed}/{len(test)} rows changed from pass 1, "
            f"{exact}/{len(test)} exact with the saved file")

    log(f"finished in {time.time() - t0:.0f} s")
    txt.close()


if __name__ == "__main__":
    main()
