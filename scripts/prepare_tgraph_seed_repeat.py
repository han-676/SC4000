#!/usr/bin/env python3
"""Create an isolated TGraph experiment with independent training randomness."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path


def transform_source(source: str) -> str:
    replacements = {
        "SEED = 42\n": "SEED = 42\nTRAIN_SEED = 42  # independent model/optimizer sampling seed\n",
        "def set_seed(s=SEED):": "def set_seed(s=TRAIN_SEED):",
        "set_seed(SEED + fold);": "set_seed(TRAIN_SEED + fold);",
        "np.random.default_rng((SEED, fold, ep))": "np.random.default_rng((TRAIN_SEED, fold, ep))",
        "set_seed(SEED); model": "set_seed(TRAIN_SEED); model",
        "np.random.default_rng((SEED, 99, ep))": "np.random.default_rng((TRAIN_SEED, 99, ep))",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"expected exactly one occurrence of {old!r}; source version differs")
        source = source.replace(old, new)

    # Persist the actual split and seeds for the paired comparison audit.
    anchor = 'FOLD_OF = make_folds([f.stem for f in ALL_FILES])'
    if source.count(anchor) != 1:
        raise ValueError("could not identify fold assignment")
    source = source.replace(anchor, anchor + '''
_split_record = dict(
    split_and_data_seed=SEED, training_seed=TRAIN_SEED,
    eval_chunk=EVAL_CHUNK,
    graphs=[dict(name=f.stem, fold=int(k)) for f, k in zip(ALL_FILES, FOLD_OF)],
)
_split_path = OUT / "split_and_seed_manifest.json"
if _split_path.exists():
    assert json.loads(_split_path.read_text()) == _split_record, "experiment seed/split settings changed"
else:
    _split_path.write_text(json.dumps(_split_record, indent=2) + "\\n")
print(f"split/data seed {SEED} | training seed {TRAIN_SEED}", flush=True)
''')
    ast.parse(source)
    return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("destination_dir", type=Path)
    args = parser.parse_args()
    origin = args.source_dir.expanduser().resolve()
    destination = args.destination_dir.expanduser().resolve()
    if destination.exists():
        parser.error(f"destination already exists: {destination}; choose a fresh directory")
    source = (origin / "tpu_nlp.py").read_text()
    transformed = transform_source(source)
    batch = (origin / "train_fold.sh").read_text()
    if not (origin / "data").is_dir():
        parser.error(f"missing data directory: {origin / 'data'}")

    destination.mkdir(parents=True)
    (destination / "out").mkdir()
    (destination / "logs").mkdir()
    (destination / "tpu_nlp.py").write_text(transformed)
    (destination / "train_fold.sh").write_text(batch)
    (destination / "data").symlink_to((origin / "data").resolve(), target_is_directory=True)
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
    metadata = {
        "source_dir": str(origin),
        "original_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "variant_source_sha256": hashlib.sha256(transformed.encode()).hexdigest(),
        "purpose": "vary TRAIN_SEED while keeping SEED (split and data) fixed at 42",
    }
    (destination / "out" / "source_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared: {destination}")
    print("Run with --set EVAL_CHUNK=64 TRAIN_SEED=43")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
