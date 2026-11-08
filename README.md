# SC4000 — TPU compiler configuration ranking

**`main` is the project's single source of truth.** It contains the reviewed
report, final submission, baseline tuning, layout ablations and tile experiments.
Use the paths below instead of switching between the former working branches.

## Start here

| Artifact / workflow | Canonical location |
|---|---|
| Reviewed report (9 pages) | [report/final_report.pdf](report/final_report.pdf) |
| Editable report | [report/report_sc4000_full.tex](report/report_sc4000_full.tex) |
| Overleaf upload | [report/overleaf_report.zip](report/overleaf_report.zip) |
| Report status and contributions | [report/report_handoff.md](report/report_handoff.md) |
| Final combined Kaggle CSV | [out/submission_final.csv](out/submission_final.csv) |
| Reproducible report evidence | [report/analysis/](report/analysis/) |
| Baseline LR/width/depth sweeps | [tpu_baseline/results/README.md](tpu_baseline/results/README.md) |
| Frozen layout A-series | [ablation/README.md](ablation/README.md) |
| Tile training and ablations | [tile_ablation/README.md](tile_ablation/README.md) |
| Earlier layout/XLA experiment records | [experiments/README.md](experiments/README.md) |
| Consolidation and cleanup record | [docs/CONSOLIDATION.md](docs/CONSOLIDATION.md) |

The submitted CSV has 894 unique IDs: 844 tile and 50 layout predictions.
SHA-256: `bcef963b5c441da8ae8aaccc477baa26092210c8fbf9a3813a64aa39599618c5`.
It is the user-identified final submission associated with reported scores
0.69644 public / 0.71890 private. The reconstruction from saved layout and tile
predictions is byte-identical. Other CSVs under `out/` are intermediate files;
`out/submission.csv` still has tile placeholders and is not the final CSV.

## Get the complete repository

Install Git LFS before cloning (some original source/result archives use LFS):

```bash
git clone --branch main https://github.com/han-676/SC4000.git
cd SC4000
git lfs install
git lfs pull
```

For an existing clean checkout:

```bash
git switch main
git pull --ff-only origin main
git lfs pull
```

Keep private data, credentials and environments out of Git. Dataset downloads and
processed arrays belong under ignored `data/` or a directory set by
`SC4000_DATA`. Historical source in
`outputs/teammate_handoff_20261024.tar.gz` and the combined baseline result ZIP
are intentionally preserved in LFS; check that they are actual archives, not
small LFS pointer files.

## Experiment boundaries

- **Layout A-series:** `ablation/`, frozen-v2 source/manifests/environment,
  grouped five-fold CV, 50 epochs, A0 plus A1/A2/A4/A5/A6 and A0 seeds 1/2.
  A3 was excluded. Use `ablation/frozen_v2.zip` for the original release.
  Frozen v1 remains only as a regression-test reference.
- **Baseline tuning:** `tpu_baseline/`, separate LR, width and depth sweeps,
  five folds / 50 epochs. The report preserves each runner's independent
  reference. Width 512 and depth 4 were tested separately; their combination
  was not. Use its own setup instructions/environment.
- **Tile:** root `tile_train.py`, `prepare.py`, `common.py`, `metrics.py`
  and related helpers; job/setup/summary scripts are in `tile_ablation/`.
  Results are in `out/tile/` and `out/tile_ablations/`. Report labels T1--T5
  distinguish tile variants from layout A-series IDs.
- **Historical work:** `src/sc4000/`, `scripts/`, `notebooks/`,
  `experiments/`, and the XLA packages preserve earlier data/model workflows.
  They are evidence and reproducibility material, not alternate current report
  or submission entry points.

The root `pyproject.toml` / `uv.lock` support the tile workflow; the frozen
layout and baseline setups are separate. Do not replace their locked packages
with the root environment. See each workflow's guide before launching a job.
Run GPU work through SLURM on TC1, not on its login node.

## Report evidence and checks

```bash
# With NumPy, pandas and SciPy available:
python ablation/ablation_table.py ablation/results/result_a*.zip --out /tmp/layout_ablation_audit

# With NumPy available:
python report/scripts/check_tile_evidence.py
python report/scripts/audit_tile_submission.py

# Dependency-free scope and wrapper checks (no GPU or submitted jobs):
python ablation/tests/test_scope.py
bash ablation/tests/test_wrappers.sh
```

Inspect per-workflow checksums with `shasum -a 256 -c SHA256SUMS` on macOS
or `sha256sum -c SHA256SUMS` on Linux. Original releases/result ZIPs remain
unchanged. Removed drafts and superseded handoffs remain retrievable from Git
history; do not restore them as competing current instructions.

## Known limitation

Exact tile inference reproduction is **deferred**. The saved CPU recomputation
matches 723/844 saved test rankings exactly; the identified final CSV itself is
verified. See [the tile evidence audit](report/analysis/tile/README.md) for the
diagnostic and uncertainty limits. No new training or submission is implied by
this consolidation.

The Kaggle competition is [Google — Fast or Slow? Predict AI Model Runtime](https://www.kaggle.com/competitions/predict-ai-model-runtime).
The dataset is [TpuGraphs](https://github.com/google-research-datasets/tpu_graphs).
This repository remains private.
