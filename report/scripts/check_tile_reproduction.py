"""Run inference diagnostics on a machine with the processed tile data and training environment.

python report/scripts/check_tile_reproduction.py --device cuda --out /path/to/new/audit-folder

Writes only to a new directory, preserving saved predictions and checkpoints. No training.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import tile_train as tile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    for split in ("valid", "test"):
        if not any((tile.PROCESSED_DIR / "tile/xla" / split).glob("*.npz")):
            parser.error(f"Missing processed {split} data under {tile.PROCESSED_DIR}; set SC4000_DATA.")
    if options.out.exists():
        parser.error("Output directory already exists; choose a new directory.")
    options.out.mkdir(parents=True)
    args = tile.parse_args(["--stage", "predict", "--device", options.device])
    paths = sorted((ROOT / "out/tile").glob("model_seed*.pt"))
    assert len(paths) == 3
    loaded = [tile.load_model(p, options.device) for p in paths]
    models = [model for model, ck in loaded]
    meta = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "device": options.device, "cuda": torch.version.cuda, "pairs": args.pairs,
            "tile_train_sha256": digest(ROOT / "tile_train.py"),
            "checkpoints": {p.name: digest(p) for p in paths},
            "gpu": torch.cuda.get_device_name() if options.device == "cuda" else None,
            "stats_sha256": digest(tile.PROCESSED_DIR / "stats_tile.npz")}
    for split in ("valid", "test"):
        meta[f"{split}_processed_sha256"] = {
            p.name: digest(p) for p in sorted((tile.PROCESSED_DIR / "tile/xla" / split).glob("*.npz"))}
    valid = tile.load_split("valid")
    vs = [tile.ensemble_scores(models, k, args) for k in valid]
    metrics = {}
    for lookup, hedge in ((False, False), (False, True), (True, False), (True, True)):
        label = f"lookup{int(lookup)}_default{int(hedge)}"
        metrics[label] = tile.summarise(tile.score_table(valid, vs, lookup=lookup, hedge=hedge))
    meta["validation"] = metrics
    with (ROOT / "out/tile/tile_predictions.csv").open() as f:
        saved = {r["ID"]: r["TopConfigs"] for r in csv.DictReader(f)}
    kernels = tile.load_split("test")
    assert {f"tile:xla:{k.name}" for k in kernels} == set(saved)
    records = []
    scores = {}
    for k in kernels:
        s = tile.ensemble_scores(models, k, args)
        scores[k.name] = s
        identifier = f"tile:xla:{k.name}"
        order = np.argsort(-s, kind="stable")
        cutoff_gap = float(s[order[4]] - s[order[5]]) if len(s) > 5 else None
        for lookup, hedge in ((False, False), (False, True), (True, False), (True, True)):
            selected = tile.rank_configs(s, k.twin if lookup else None,
                                         tile.default_row(k) if hedge else None)
            pred = ";".join(map(str, k.idx[selected[:5]]))
            records.append({"ID": identifier, "lookup": lookup, "default": hedge,
                            "has_twin": k.has_twin, "saved": saved[identifier], "recomputed": pred,
                            "exact": pred == saved[identifier],
                            "same_set": set(pred.split(";")) == set(saved[identifier].split(";")),
                            "model_cutoff_gap": cutoff_gap})
        print(f"{k.name}: scored {k.c} configs", flush=True)
    with (options.out / "test_comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(options.out / "test_ensemble_scores.npz", **scores)
    for lookup, hedge in ((False, False), (False, True), (True, False), (True, True)):
        rows = [r for r in records if r["lookup"] == lookup and r["default"] == hedge]
        print(f"lookup={lookup} default={hedge}: {sum(r['exact'] for r in rows)}/{len(rows)} exact; "
              f"{sum(r['same_set'] for r in rows)} same set", flush=True)
    (options.out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
