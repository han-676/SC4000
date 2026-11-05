# Baseline tuning results

Job 2 (width sweep), account `vanthang001`, is complete. See [WIDTH_SWEEP_vanthang001.md](WIDTH_SWEEP_vanthang001.md) for all settings, observed results, validation, recommendation and analysis-owner actions.

Files:

- `hp_results_vanthang001.zip`: original cluster result archive, about 38 MB; ordinary Git file, no Git LFS needed.
- `SHA256SUMS`: checksum matching the cluster and downloaded file.
- `hp_report_width_vanthang001.csv`: four-row transcription of the rounded report in the job log, not the original full-precision cluster CSV.

After these changes are published to `baseline`, retrieve them in a clone checked out on that branch:

```bash
git switch baseline
git pull --ff-only origin baseline
cd tpu_baseline/results
sha256sum -c SHA256SUMS
```

On macOS: `shasum -a 256 -c SHA256SUMS`.

Use `TUNING_GUIDE.md` Part C2 to combine archives and regenerate comparisons. This handoff does not resume the separate ablation phases or request additional training.
