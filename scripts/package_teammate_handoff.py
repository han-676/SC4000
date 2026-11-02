#!/usr/bin/env python3
"""Collect the selected TC1 runs for review; does not submit to Kaggle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def read_csv(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["ID", "TopConfigs"]:
            raise ValueError(f"unexpected CSV schema: {path}")
        return list(reader)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home-dir", type=Path, default=Path.home())
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    home = args.home_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    archive = output.with_name(output.name + ".tar.gz")
    if output.exists() or archive.exists():
        parser.error("output directory/archive already exists; choose a fresh name")
    project = home / "SC4000"
    sample = project / "data" / "sample_submission.csv"
    expected_rows = read_csv(sample)
    expected = {row["ID"] for row in expected_rows}
    if len(expected) != len(expected_rows):
        raise ValueError("duplicate sample IDs")

    runs = [
        ("layout:xla:random", home / "tpu_xla_random", 128),
        ("layout:xla:default", home / "tpu_xla_default_eval64", 64),
        ("layout:nlp:random", home / "tpu_layout_nlp_random", 128),
        ("layout:nlp:default", home / "tpu_layout_nlp_default", 64),
    ]
    # Resolve and validate all required inputs before creating the package.
    inputs = [(sample, Path("sample_submission.csv"))]
    summaries = []
    seen = set()
    for collection, root, chunk in runs:
        slug = collection.replace(":", "_")
        prediction = root / "out" / f"pred_{slug}_folds.csv"
        component = read_csv(prediction)
        ids = {row["ID"] for row in component}
        required = {key for key in expected if key.startswith(collection + ":")}
        if ids != required or len(ids) != len(component) or seen & ids:
            raise ValueError(f"missing, extra, or duplicate component IDs: {collection}")
        seen.update(ids)
        for row in component:
            indices = [int(value) for value in row["TopConfigs"].split(";")]
            if not indices or sorted(indices) != list(range(len(indices))):
                raise ValueError(f"invalid full layout permutation: {row['ID']}")
        folds = []
        per_graph = {}
        for fold in range(5):
            done = root / "out" / f"done_fold{fold}.json"
            result = json.loads(done.read_text())
            if result["fold"] != fold or len(result["per_graph"]) != result["n_valid"]:
                raise ValueError(f"inconsistent fold metadata: {done}")
            if per_graph.keys() & result["per_graph"].keys():
                raise ValueError(f"overlapping held-out graph names: {collection}")
            per_graph.update(result["per_graph"])
            folds.append(result)
            for name in (f"done_fold{fold}.json", f"model_fold{fold}.pt"):
                inputs.append((root / "out" / name, Path(slug) / "out" / name))
            history = root / "out" / f"history_fold{fold}.csv"
            if history.is_file():
                inputs.append((history, Path(slug) / "out" / history.name))
        inputs.extend([
            (prediction, Path("predictions") / f"{slug}.csv"),
            (root / "tpu_nlp.py", Path(slug) / "tpu_nlp.py"),
            (root / "train_fold.sh", Path(slug) / "train_fold.sh"),
        ])
        inputs.extend((path, Path(slug) / "logs" / path.name) for path in sorted((root / "logs").glob("*.out")))
        inputs.extend((path, Path(slug) / "logs" / path.name) for path in sorted((root / "logs").glob("*.err")))
        summaries.append(dict(
            collection=collection, prediction_rows=len(component), eval_chunk=chunk,
            cv_mean_graph_tau=sum(per_graph.values()) / len(per_graph),
            held_out_graphs=len(per_graph),
            selected_folds=sorted(folds, key=lambda item: item["val_tau_final"], reverse=True)[:4],
        ))
        # Keep the package summary small; detailed per-graph results are in done files.
        summaries[-1]["selected_folds"] = [item["fold"] for item in summaries[-1]["selected_folds"]]

    tile_root = project / "outputs" / "tile_mlp_baseline_seed42"
    tile_pred = project / "outputs" / "tile_mlp_predictions"
    tile_rows = read_csv(tile_pred / "pred_tile_xla_mlp.csv")
    tile_ids = {row["ID"] for row in tile_rows}
    required = {key for key in expected if key.startswith("tile:xla:")}
    if tile_ids != required or len(tile_ids) != len(tile_rows) or seen & tile_ids:
        raise ValueError("tile component IDs differ from sample submission")
    for row in tile_rows:
        values = [int(value) for value in row["TopConfigs"].split(";")]
        if not 1 <= len(values) <= 5 or len(set(values)) != len(values) or min(values) < 0:
            raise ValueError(f"invalid tile selection: {row['ID']}")
    seen.update(tile_ids)
    if seen != expected:
        raise ValueError("five components do not cover the complete sample ID set")
    tile_summary = json.loads((tile_root / "run_summary.json").read_text())
    summaries.append(dict(collection="tile:xla", prediction_rows=len(tile_rows),
                          validation=tile_summary["validation"], best_epoch=tile_summary["best_epoch"]))
    inputs.append((tile_pred / "pred_tile_xla_mlp.csv", Path("predictions/tile_xla.csv")))
    for directory, destination in [(tile_root, Path("tile_xla/training")), (tile_pred, Path("tile_xla/prediction"))]:
        inputs.extend((path, destination / path.name) for path in sorted(directory.iterdir()) if path.is_file())
    for name in ["train_tile_baseline.py", "predict_tile_baseline.py", "tile_diagnostics.py"]:
        inputs.append((project / "scripts" / name, Path("tile_xla/scripts") / name))
    freeze = home / "tpu_nlp" / "environment_freeze.txt"
    if freeze.is_file():
        inputs.append((freeze, Path("environment_freeze.txt")))
    for path, _ in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)

    for source, relative in inputs:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (output / "results_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    lines = [
        "# Trained model handoff", "",
        "Five component CSVs in predictions/ jointly cover all sample submission IDs.",
        "The recipient should merge these rows by ID and retain sample-submission row order.",
        "A complete merged Kaggle CSV has not been generated or submitted by this package.", "",
        "| Collection | Prediction rows | Validation result |",
        "|---|---:|---:|",
    ]
    for result in summaries:
        metric = (f"CV tau {result['cv_mean_graph_tau']:.6f}" if "cv_mean_graph_tau" in result
                  else f"normalized tile score {result['validation']['all']['normalized_score']:.6f}")
        lines.append(f"| {result['collection']} | {result['prediction_rows']} | {metric} |")
    lines.extend([
        "", "## Review notes", "",
        "- Validation results are local, not Kaggle leaderboard scores.",
        "- Layout CV numbers evaluate held-out fold models, not the final ensemble directly.",
        "- Validation uses up to 3,000 configurations and ten shuffled passes per graph.",
        "- Layout model selection keeps the four folds with highest validation tau; fold difficulty can confound this rule.",
        "- Runtime EVAL_CHUNK overrides matter: XLA/default and NLP/default use 64; both random collections use 128.",
        "- Reproduction must use the matching source, checkpoint, normalization state, and effective chunk size.",
        "- Tile uses the epoch-15 learned MLP, which trails the candidate-index diagnostic on validation.",
        "- The official tile runtime-normalization convention remains to be verified; both raw and normalized results are supplied.",
        "- Sixteen tile test graphs have fewer than five candidates. Their rows contain every available candidate; verify Kaggle parser acceptance before submitting.",
        "- Test runtime labels were not read by the tile predictor.",
        "- All five layout fold checkpoints are included, with fold completion metadata and available histories/logs.",
        "- Training was seeded but repeated-seed robustness was deferred.", "",
        "See results_summary.json and each collection's metadata for detailed metrics.",
    ])
    (output / "README.md").write_text("\n".join(lines) + "\n")
    manifest = {}
    for path in sorted(output.rglob("*")):
        if path.is_file():
            manifest[str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output, arcname=output.name)
    print(json.dumps(summaries, indent=2))
    print(f"Verified component coverage: {len(seen)} unique IDs")
    print(f"Package: {archive}")
    print(f"Archive size: {archive.stat().st_size / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
