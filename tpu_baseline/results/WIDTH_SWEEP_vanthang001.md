# Width sweep handoff — vanthang001

**Later update (2026-11-05):** the same account also completed the depth sweep. The [combined handoff](WIDTH_DEPTH_SWEEPS_vanthang001.md) includes all original width results unchanged, depths 3/4 and the original full-precision `hp_report.csv`. Use that combined archive for analysis; this document and the width-only archive remain the historical Job 2 record.

Status (2026-11-05): assigned Job 2 finished; result archive packaged, downloaded and checksum-verified. Analysis teammate acceptance and combined LR/width/depth selection remain pending. No additional tuning or final 100-epoch job was run by this account.

## Run and provenance

- TC1 account: `vanthang001`; folder: `~/tpu_baseline`; batch job: **72296**.
- Code: branch `baseline`, commit `ab2d06d233ebaf4a1db4af3c4b53cf1681ab3d55`, folder `tpu_baseline/`. No baseline.py or shell-script edits were made for this job.
- Uploaded code ZIP SHA-256: `106b2413daecd650ce22d32c6b7ea099c935fbac7b7fbfb29ae626f64b406524` (ZIP generated from that commit's exact folder).
- Model: baseline raw layout/config inputs, plain GraphSAGE with mean aggregation. This is separate from the TGraph ablation study.
- Data: `layout:nlp:default`, 198 train + 20 valid graphs; 218 held-out graphs across five family-grouped folds; 17 test graphs.
- Fixed: LR 0.001, depth 2, 64 configs/step, 50 epochs, DATA_SEED=42, TRAIN_SEED=42. Only HIDDEN and the identifying RUN_NAME differed among the four saved settings.
- Submitted with plain `sbatch hp_width.sh` after clearing HP_LR/HP_W/HP_D/HP_K/HP_EPOCHS. Sweep order: 256 → 128 → 512 → 64. The LR sweep was not awaited or used to select this job's learning rate.
- Setup printed ENV OK; Torch 2.14.1+cu126. Default and width-512 quick checks passed CHECK OK and LEARNS (jobs 72294 and 72295); both retained 64 configs on the largest graph.

## Observed comparison

Values below are the rounded `cv_report` table at the end of `logs/hp_width_72296.out` inside the result ZIP. `hp_report_width_vanthang001.csv` transcribes that table, with blank reference comparison cells replacing NaN. It is **not** a downloaded copy of the original full-precision `hp_report.csv`, which the guide's packing command did not include. The analysis owner can regenerate the report from all per-graph results.

| Width | Mean tau | Fold mean ± std | Paired delta vs 256 | 95% family-bootstrap CI | Better / worse / tied | Last-epoch tau | sec/epoch | GPU GB | Params | cfg_step / cfg_big |
|---:|---:|---|---:|---|---|---:|---:|---:|---:|---|
| 512 | 0.4851 | 0.4852 ± 0.0064 | +0.0117 | [0.0075, 0.0163] | 155 / 62 / 1 | 0.4851 | 11.9558 | 4.1953 | 1350657 | 64 / 64 |
| 256 | 0.4734 | 0.4735 ± 0.0112 | reference | — | — | 0.4734 | 4.6040 | 2.1268 | 348673 | 64 / 64 |
| 128 | 0.4668 | 0.4670 ± 0.0111 | −0.0066 | [−0.0135, −0.0006] | 85 / 131 / 2 | 0.4662 | 2.3079 | 1.1000 | 93441 | 64 / 64 |
| 64 | 0.4558 | 0.4559 ± 0.0087 | −0.0176 | [−0.0273, −0.0091] | 80 / 138 / 0 | 0.4549 | 1.6041 | 0.5835 | 27265 | 64 / 64 |

Mean tau averages all 218 held-out graphs; fold_std is variation between the five fold means. Paired deltas and their intervals compare the same graphs to width 256. Better/worse counts use the report's tie threshold; tied counts above are 218 minus those two reported counts.

**Width recommendation: 512**, at the tested LR 0.001/depth 2. It passes the guide's rule (`delta > 0.01` AND `ci_lo > 0`). Its epochs cost about 2.6× the default, with about 2× peak GPU memory. Every completed fold retained mean configs/step=64 and largest-graph configs/step=64, so no reduced config batch was observed for the wider setting. Keep all four results, including the weaker widths.

This is one 50-epoch width sweep with one training seed. It does not establish the best joint LR/depth/width configuration or a final 100-epoch baseline score. Combining winners and acknowledging same-fold selection bias are the analysis owner's Part D work.

## Archive and verification

File: `hp_results_vanthang001.zip` (about 38 MB).
SHA-256: `6c7fb19b525a3b9db241ea4c4b5ba3fa2cc5215b8d8dc9e2d0523e86645bf160`.

Contains all four `out_hp_*` folders (5 done-fold JSONs, histories, step records, best checkpoints, settings and generated submissions per setting) plus `logs/hp_width_72296.out` and `.err`. Resume states `state_*.pt` are excluded. Submission files cover this collection's 17 test rows; other collection rows retain sample values and should not be mistaken for a complete competitive submission.

Local validation passed: checksum equals TC1 packaging output, ZIP integrity, no resume states, 20 done-fold records, non-overlapping 218 held-out graphs per setting, identical fold memberships across settings, matching best/last graph sets, unchanged fixed run settings, all 20 best checkpoints present, observed means matching the logged report to its printed precision, and 64 configs per step for every fold. No cluster reruns or code changes were needed. The ZIP does not contain source or a software freeze; use the recorded commit for code provenance, and ask the runner for a full environment record if required.

## Analysis owner actions

1. Retrieve the result archive and verify `SHA256SUMS` as described in the results README.
2. Preserve every teammate's original ZIP separately. Each includes an independently trained default run with the same folder name. The guide's `unzip -n` retains the first default copied into the combined directory; keep track of which account supplied that reference, and regenerate paired comparisons against it. Do not assume separate default runs are byte-identical.
3. Use the guide's Part C2 procedure in the unchanged baseline package with canonical data and the combined outputs: `python baseline.py --stage cv_report`. No GPU job or further tuning is required to retrieve this account's results.
4. Combine with LR/depth sweep results, publish the full tables, and make the Part D decision. No new job from this account is authorized by this handoff alone.
5. Confirm archive acceptance before the runner removes cluster outputs. Cluster checkpoints and resume files are retained meanwhile.
