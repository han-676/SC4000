#!/usr/bin/env python3
"""Prepare an isolated NLP layout experiment from the audited XLA pipeline."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path


def adapt_source(source: str, search: str) -> str:
    settings = {
        "COLLECTION": repr(f"layout:nlp:{search}"),
        "CONFIGS_PER_GRAPH": "128" if search == "random" else "64",
        "EVAL_CHUNK": "128" if search == "random" else "64",
        "EPOCHS": "100",
        "FULL_EPOCHS": "100",
    }
    for key, value in settings.items():
        # EVAL_CHUNK shares a line with other evaluation settings.
        pattern = rf"(?m)(^|;[ \t]*){key}\s*=\s*(?:\"[^\"]*\"|'[^']*'|[0-9_]+)"
        source, count = re.subn(pattern, lambda match: match.group(1) + f"{key} = {value}", source)
        if count != 1:
            raise ValueError(f"expected one assignment for {key}, found {count}")
    source = source.replace("xla has ~70 graphs (vs 227 nlp): more epochs for a similar number of updates",
                            "NLP baseline; validate runtime using the check stage")
    source = source.replace("~same number of optimizer steps as the nlp full model (227 graphs x 100)",
                            "NLP full-data baseline; run only after validation")
    source = source.replace("2 folds run in parallel", "folds must run sequentially under the one-GPU account limit")
    # Make the module's first description match the selected collection.
    source = re.sub(r"TpuGraphs layout:xla:(random|default)", f"TpuGraphs layout:nlp:{search}", source)
    if "max(1, min(CONFIGS_PER_GRAPH, g.c," not in source:
        raise ValueError("source is missing the audited singleton-sampler correction")
    ast.parse(source)
    return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path, help="Shared directory containing npz/ and sample_submission.csv")
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--search", required=True, choices=["random", "default"])
    args = parser.parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    destination = args.destination.expanduser().resolve()
    if destination.exists():
        parser.error(f"destination exists: {destination}; choose a fresh directory")
    counts = {}
    for split in ("train", "valid", "test"):
        counts[split] = len(list((data_dir / "npz" / "layout" / "nlp" / args.search / split).glob("*.npz")))
    if not all(counts.values()) or not (data_dir / "sample_submission.csv").is_file():
        parser.error(f"missing shared NLP data or sample submission; counts={counts}")
    source = (source_dir / "tpu_nlp.py").read_text()
    adapted = adapt_source(source, args.search)
    batch = (source_dir / "train_fold.sh").read_text()
    prefix = "nr" if args.search == "random" else "nd"
    batch, count = re.subn(r"(?m)^#SBATCH --job-name=.*$", f"#SBATCH --job-name={prefix}_fold", batch)
    if count != 1:
        raise ValueError("unexpected training batch script")
    destination.mkdir(parents=True)
    (destination / "out").mkdir()
    (destination / "logs").mkdir()
    (destination / "data").symlink_to(data_dir, target_is_directory=True)
    (destination / "tpu_nlp.py").write_text(adapted)
    (destination / "train_fold.sh").write_text(batch)
    (destination / "status.sh").write_text('''#!/bin/bash
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
squeue -u "$USER"
for f in logs/*_fold_*.out; do
    [ -f "$f" ] || continue
    echo "--- $f"
    tail -n 6 "$f"
done
echo "--- finished folds"
ls out/done_fold*.json 2>/dev/null
[ ! -f out/submission_folds.csv ] || echo "submission ready: out/submission_folds.csv"
''')
    metadata = dict(
        collection=f"layout:nlp:{args.search}", counts=counts,
        source_dir=str(source_dir), data_dir=str(data_dir),
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        adapted_sha256=hashlib.sha256(adapted.encode()).hexdigest(),
        epochs=100, full_epochs=100,
        configs_per_graph=128 if args.search == "random" else 64,
        eval_chunk=128 if args.search == "random" else 64,
        status="prepared; check-stage validation required before training",
    )
    (destination / "out" / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(f"Prepared: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
