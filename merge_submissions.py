"""Merge per-task submission CSVs into one Kaggle submission.

Rows are matched by ID: every later file overrides the rows of the base for the IDs it contains, so
the tile and layout predictions (or one layout file per collection) can be produced separately.

    uv run merge_submissions.py out/tile/submission_with_tile.csv layout_nlp_random.csv layout_xla_default.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("base", type=Path, help="full submission (e.g. out/tile/submission_with_tile.csv)")
ap.add_argument("parts", type=Path, nargs="+", help="CSVs whose rows replace the base rows with the same ID")
ap.add_argument("--sample", type=Path, default=Path("data/sample_submission.csv"), help="defines the required IDs")
ap.add_argument("-o", "--out", type=Path, default=Path("out/submission.csv"))
args = ap.parse_args()

sub = pd.read_csv(args.base, dtype=str).set_index("ID")
for p in args.parts:
    part = pd.read_csv(p, dtype=str).set_index("ID")
    unknown = part.index.difference(sub.index)
    if len(unknown):
        sys.exit(f"{p}: {len(unknown)} IDs not in {args.base}, e.g. {unknown[0]}")
    sub.loc[part.index, "TopConfigs"] = part["TopConfigs"]
    print(f"{p}: replaced {len(part)} rows ({', '.join(sorted(part.index.str.rsplit(':', n=1).str[0].unique()))})")

if args.sample.exists():
    sample = pd.read_csv(args.sample, dtype=str)
    missing = set(sample.ID) - set(sub.index)
    if missing or len(sub) != len(sample):
        sys.exit(f"ID mismatch with {args.sample}: {len(sub)} rows vs {len(sample)}, {len(missing)} missing")
    sub = sub.loc[sample.ID]  # sample's row order

# any row still equal to the sample's placeholder was not predicted
if args.sample.exists():
    same = (sub["TopConfigs"].values == sample["TopConfigs"].values)
    left = sub.index[same].str.rsplit(":", n=1).str[0].value_counts()
    if len(left):
        print("WARNING: rows still identical to the sample submission:\n" + left.to_string())

args.out.parent.mkdir(parents=True, exist_ok=True)
sub.reset_index().to_csv(args.out, index=False)
print(f"wrote {len(sub)} rows -> {args.out}")
