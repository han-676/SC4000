# Learning-rate sweep handoff — giahan001

> Original runner record. Current reviewed results are consolidated on `main`;
> see `README.md` here and `../../report/report_handoff.md`. Pending actions
> below describe the original handoff date, not a new training request.

Status (2026-11-06): Job 1 finished; archive packaged and validated on TC1. Analysis teammate acceptance and the joint LR/width/depth decision remain pending. No additional tuning or final 100-epoch job was run by this account.

## Execution and fixed settings

- TC1 account `giahan001`; working directory `~/tpu_baseline`; Tesla V100-PCIE-32GB on node TC1N01; Torch 2.14.1+cu126; setup printed ENV OK.
- Batch job **72481**, submitted with plain `sbatch hp_lr.sh`; state COMPLETED, exit 0:0, elapsed 02:26:57, no resubmission. The log ends with `=== sweep finished` and the report table; the `.err` file is empty. Quick check job 72479 passed with CHECK OK and LEARNS.
- Code: `baseline` commit `ab2d06d233ebaf4a1db4af3c4b53cf1681ab3d55`, exported with `git archive`. Git hashes of `baseline.py`, `hp_lr.sh` and `hp_common.sh` match that commit after the run. No code or script edits.
- `logs/` is not tracked in the repository, so it was created with `mkdir` before submitting. A checkout from Git needs this step, or `#SBATCH --output=logs/...` has nowhere to write.
- Data: layout:nlp:default, 198 train + 20 valid graphs, merged into 218 held-out graphs across five family-grouped folds; 17 test graphs.
- Fixed: width 256, depth 2, CONFIGS_PER_GRAPH=64, EPOCHS=50, DATA_SEED=42, TRAIN_SEED=42. Only LR and the identifying RUN_NAME differ among the three settings. Sweep order: 0.001 → 0.0003 → 0.003.

## Observed results

Rounded display below. `hp_report_lr_giahan001.csv` is the exact, full-precision `hp_report.csv` from the cluster.

| LR | Mean tau | Fold mean ± std | Paired delta vs default | 95% family-bootstrap CI | Better / worse / tied | Last epoch | sec/epoch | GPU GB | Params | cfg_step / cfg_big |
|---:|---:|---|---:|---|---|---:|---:|---:|---:|---|
| 0.003 | 0.4792 | 0.4793 ± 0.0109 | +0.0062 | [0.0004, 0.0123] | 132 / 86 / 0 | 0.4793 | 5.0876 | 2.1268 | 348673 | 64 / 64 |
| 0.001 | 0.4731 | 0.4732 ± 0.0107 | reference | — | — | 0.4734 | 5.1134 | 2.1268 | 348673 | 64 / 64 |
| 0.0003 | 0.4558 | 0.4559 ± 0.0096 | −0.0173 | [−0.0251, −0.0101] | 77 / 141 / 0 | 0.4546 | 5.1159 | 2.1268 | 348673 | 64 / 64 |

**LR recommendation: keep the default 0.001**, at the tested width 256/depth 2. Under the guide's rule (`delta > 0.01` AND `ci_lo > 0`), no setting qualifies. LR 0.003 has `ci_lo > 0` but its delta of +0.0062 is below the required 0.01. LR 0.0003 is worse: its whole interval is below zero. All three cost the same in practice, so cost doesn't separate them.

This is one 50-epoch sweep with one training seed at width 256/depth 2. It doesn't establish how LR behaves at width 512 or depth 4; the handoff [WIDTH_DEPTH_SWEEPS_vanthang001.md](WIDTH_DEPTH_SWEEPS_vanthang001.md) records those as separate recommendations with their combination untested.

## Agreement with the vanthang001 default

This account's `hp_lr0.001_w256_d2_k64` is an independent run of the same setting as the default in the `vanthang001` archive. Fold memberships are identical. Mean tau is 0.473081 here and 0.473385 there (difference −0.000304), though individual graphs differ by up to 0.1049. The runs are not byte-identical, so record which account supplies the reference when combining (see below).

## Artifacts and verification

File: `hp_results_giahan001.zip`, 23,610,421 bytes, ordinary Git file, no Git LFS needed.

```text
SHA-256: 26832fde3e5d822effdfaa27ef09ab1ff3358a45e780f105ec82190c9e1a0158
```

Contains three run folders (15 done-fold JSONs, histories, step records, run settings, 15 best checkpoints, per-setting submissions) plus `logs/hp_lr_72481.out` and `.err`. Resume states `state_*.pt` are excluded. `hp_report.csv` isn't in the ZIP because the guide's packing command doesn't include it; it's published alongside as the CSV above. Submission files predict this collection's 17 test rows; other collection rows retain sample values.

Validation run on TC1 from the ZIP's contents: ZIP integrity; no resume states; five folds and 218 non-overlapping held-out graphs per setting; identical fold memberships across settings and with the `vanthang001` default; best/last graph sets match; fixed settings agree; all checkpoints present; CSV means, last-epoch means, paired deltas and better/worse counts agree with per-graph JSONs; every fold used 64 configs/step. The bootstrap intervals are those produced by the cluster report and weren't recomputed. The ZIP contains no source or full software freeze; use the commit above for code provenance.

## Analysis teammate: next steps

1. Pull `baseline` and verify `SHA256SUMS` following [README.md](README.md).
2. Import this ZIP with the `vanthang001` combined archive using Part C2 of `TUNING_GUIDE.md`. Both contain `hp_lr0.001_w256_d2_k64`, and `unzip -n` keeps whichever comes first. Paired comparisons depend on that choice, so record which account supplied it and regenerate the report.
3. Report every setting and decide the final joint configuration for Part D. This handoff doesn't authorize further jobs.
4. Confirm acceptance before the runner removes cluster outputs. Checkpoints and resume files are retained on TC1 meanwhile.
