#!/usr/bin/env python
"""Merge the model predictions of every finished collection into ONE Kaggle submission.
Run from anywhere:  source ~/tpu_nlp/activate_env.sh && python ~/tpu_xla_random/merge_all.py"""
import pandas as pd
from pathlib import Path
H = Path.home()
folders = {"layout:nlp:random": "tpu_nlp", "layout:nlp:default": "tpu_nlp_default",
           "layout:xla:random": "tpu_xla_random", "layout:xla:default": "tpu_xla_default"}
base = next(p for p in [H / f / "data" / "sample_submission.csv" for f in folders.values()] if p.exists())
sub = pd.read_csv(base); used = []
for coll, f in folders.items():
    p = next((H / f / "out" / n for n in ("submission_full.csv", "submission_both.csv", "submission_folds.csv") if (H / f / "out" / n).exists()), None)
    if p is None:
        print(f"{coll:22s} no submission yet (keeps sample values)"); continue
    s = pd.read_csv(p).set_index("ID").TopConfigs
    m = sub.ID.str.startswith(coll + ":")
    sub.loc[m, "TopConfigs"] = sub.loc[m, "ID"].map(s).fillna(sub.loc[m, "TopConfigs"])
    print(f"{coll:22s} {m.sum():3d} rows from {p}"); used.append(coll)
out = H / "submission_all.csv"; sub.to_csv(out, index=False)
print(f"wrote {out}  (our models: {used})")
