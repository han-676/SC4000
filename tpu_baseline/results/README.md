# Baseline tuning results

Job 1 (learning rate), account `giahan001`, is complete: see [LR_SWEEP_giahan001.md](LR_SWEEP_giahan001.md). Its recommendation is to keep LR 0.001.

Jobs 2 (width) and 3 (depth), account `vanthang001`, are complete. The preferred handoff is now the combined archive: see [WIDTH_DEPTH_SWEEPS_vanthang001.md](WIDTH_DEPTH_SWEEPS_vanthang001.md) for all six settings, recommendations, validation and analysis-owner actions. [WIDTH_SWEEP_vanthang001.md](WIDTH_SWEEP_vanthang001.md) preserves the earlier width-only record.

Files:

- `hp_results_vanthang001.zip`: original cluster result archive, about 38 MB; ordinary Git file, no Git LFS needed.
- `hp_results_vanthang001_width_depth.zip`: original combined cluster archive, 62.4 MB, stored through Git LFS; includes all width results plus depths 3/4 and the original `hp_report.csv`.
- `hp_results_giahan001.zip`: LR sweep cluster archive, about 24 MB; ordinary Git file, no Git LFS needed.
- `hp_report_lr_giahan001.csv`: exact original report CSV from the LR sweep, with three rows and full stored precision.
- `SHA256SUMS`: checksums matching the cluster files.
- `hp_report_width_vanthang001.csv`: four-row transcription of the rounded report in the job log, not the original full-precision cluster CSV.
- `hp_report_width_depth_vanthang001.csv`: exact original report CSV from the combined archive, with six rows and full stored precision.

Retrieve from `baseline` (install Git LFS first if your machine does not have it):

```bash
git switch baseline
git pull --ff-only origin baseline
git lfs install
git lfs pull --include="tpu_baseline/results/hp_results_vanthang001_width_depth.zip"
cd tpu_baseline/results
sha256sum -c SHA256SUMS
```

On macOS: `shasum -a 256 -c SHA256SUMS`.

Use `TUNING_GUIDE.md` Part C2 to combine teammate results and regenerate comparisons. Import the combined archive once; it already contains everything in this account's earlier width-only archive. Retain the earlier ZIP as history. This handoff does not resume the separate ablation phases or request additional training.
