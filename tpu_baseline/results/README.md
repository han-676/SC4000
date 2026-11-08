# Baseline tuning results on main

All completed LR, width and depth results are available here on `main`.
The reviewed interpretation is in `report/report_sc4000_full.tex` and
`report/analysis/baseline/`.

| Result | Files |
|---|---|
| LR sweep, giahan001 | `hp_results_giahan001.zip`, `hp_report_lr_giahan001.csv`, [handoff](LR_SWEEP_giahan001.md) |
| Width + depth, vanthang001 | `hp_results_vanthang001_width_depth.zip`, `hp_report_width_depth_vanthang001.csv`, [handoff](WIDTH_DEPTH_SWEEPS_vanthang001.md) |

The combined width/depth ZIP is the unchanged 62.4 MB original cluster archive,
stored in Git LFS. It includes the entire earlier width-only delivery; the
duplicate ZIP, rounded CSV and width-only handoff were removed from the current
tree. Their provenance remains in the `baseline` branch's Git history.

Retrieve the current files:

```bash
git switch main
git pull --ff-only origin main
git lfs pull --include="tpu_baseline/results/hp_results_vanthang001_width_depth.zip"
cd tpu_baseline/results
sha256sum -c SHA256SUMS
```

On macOS use `shasum -a 256 -c SHA256SUMS`.

Every run uses five folds and 50 epochs. The LR reference (0.4731) and width/depth
reference (0.4734) are independent executions, so paired deltas retain their
original study reference. LR 0.001 is retained under the predefined rule.
Width 512/depth 2 and width 256/depth 4 independently qualify over the default;
the latter is the cheaper tested follow-up candidate. Width 512/depth 4 is
untested. No configs-per-step sweep results are published.

Original result ZIPs, full-precision CSVs, source code and job scripts are
unchanged. Historical handoffs describe the original runs; their branch names
and pending analysis-owner actions are historical, not instructions to abandon
the consolidated main branch.
