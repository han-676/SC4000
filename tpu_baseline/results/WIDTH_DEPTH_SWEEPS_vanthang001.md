# Width and depth handoff — vanthang001

> Original runner record. Current results are consolidated on `main`; see
> `README.md` here and `../../report/report_handoff.md`. The combined archive
> remains unchanged; the earlier width-only duplicate is retained in Git
> history rather than in the current tree. Pending actions below describe
> the original handoff date, not a requirement to restart analysis or training.

Status (2026-11-05): assigned width and depth sweeps completed, archives packaged, downloaded and verified. The combined archive is ready for the analysis teammate; acceptance and the joint tuning decision remain pending. No combined width-512/depth-4 or final 100-epoch run has been performed by this account.

## Execution and fixed settings

- TC1 account `vanthang001`; working directory `~/tpu_baseline`; Tesla V100-PCIE-32GB; Torch 2.14.1+cu126; setup printed ENV OK.
- Original code: `baseline` commit `ab2d06d233ebaf4a1db4af3c4b53cf1681ab3d55`. No baseline.py or shell-script edits were made for either job.
- Data: layout:nlp:default, 198 train + 20 valid graphs, merged into 218 held-out graphs across five family-grouped CV folds; 17 test graphs.
- Fixed LR=0.001, CONFIGS_PER_GRAPH=64, EPOCHS=50, DATA_SEED=42, TRAIN_SEED=42. Baseline raw layout/config inputs and mean GraphSAGE aggregation.
- Width job **72296**: 256 → 128 → 512 → 64, depth fixed at 2; default and width-512 quick checks passed in jobs 72294/72295.
- Depth job **72435**: 2 → 3 → 4, width fixed at 256. Depth 2 skipped as already complete, reusing the exact prior default. Depth-4 quick check passed in job 72434 with CHECK OK, LEARNS, and 64 configs on the largest graph.
- Both jobs submitted with the HP_* environment overrides cleared. Each log ends with `=== sweep finished` and the report table.

## Observed results

Rounded display below. `hp_report_width_depth_vanthang001.csv` is the exact, full-precision `hp_report.csv` extracted from the combined archive, not a table transcription.

| Width | Depth | Mean tau | Fold mean ± std | Paired delta vs default | 95% family-bootstrap CI | Better / worse / tied | Last epoch | sec/epoch | GPU GB | Params | cfg_step / cfg_big |
|---:|---:|---:|---|---:|---|---|---:|---:|---:|---:|---|
| 512 | 2 | 0.4851 | 0.4852 ± 0.0064 | +0.0117 | [0.0075, 0.0163] | 155 / 62 / 1 | 0.4851 | 11.9558 | 4.1953 | 1350657 | 64 / 64 |
| 256 | 4 | 0.4850 | 0.4851 ± 0.0131 | +0.0116 | [0.0072, 0.0161] | 150 / 64 / 4 | 0.4846 | 8.0705 | 2.5035 | 611329 | 64 / 64 |
| 256 | 3 | 0.4813 | 0.4814 ± 0.0070 | +0.0080 | [0.0039, 0.0120] | 144 / 72 / 2 | 0.4813 | 6.3582 | 2.3152 | 480001 | 64 / 64 |
| 256 | 2 | 0.4734 | 0.4735 ± 0.0112 | reference | — | — | 0.4734 | 4.6040 | 2.1268 | 348673 | 64 / 64 |
| 128 | 2 | 0.4668 | 0.4670 ± 0.0111 | −0.0066 | [−0.0135, −0.0006] | 85 / 131 / 2 | 0.4662 | 2.3079 | 1.1000 | 93441 | 64 / 64 |
| 64 | 2 | 0.4558 | 0.4559 ± 0.0087 | −0.0176 | [−0.0273, −0.0091] | 80 / 138 / 0 | 0.4549 | 1.6041 | 0.5835 | 27265 | 64 / 64 |

Mean tau averages all 218 graphs. Fold std describes spread between the five fold means, not a confidence interval. Delta and CI compare matched graphs against width 256/depth 2. Tied counts are the remaining graphs after the report's better/worse threshold (absolute delta <= 1e-4).

Under the guide's per-hyperparameter rule (`delta > 0.01` AND `ci_lo > 0`), width **512** and depth **4** each qualify over their default in their respective sweep. Depth 3 does not cross the required 0.01 improvement threshold. All completed folds retained mean and largest-graph configs/step of 64, so neither sweep showed a config-batch reduction confound.

Width 512 costs about 2.6× the default epoch time; depth 4 costs about 1.75×. Width 512/depth 2 and width 256/depth 4 have nearly equal observed mean scores, but their paired intervals here are against the default, not against each other. The results do not establish that one of those two settings is superior. Combining width/depth winners may have interactions and requires the team's separate final-run decision after reviewing the LR sweep.

## Artifacts and verification

Preferred archive: `hp_results_vanthang001_width_depth.zip`, 62,419,302 bytes, Git LFS.

```text
SHA-256: 2a959f8f24905729835dfd383acb60418512eb46a25a19d9847a276443695fbf
```

Contains six run folders: all four width settings plus width-256 depths 3 and 4; 30 done-fold JSONs, histories, step records, run settings, 30 best checkpoints, per-setting submissions, both sweep logs, and original `hp_report.csv`. Resume states `state_*.pt` are excluded. Submission files predict this collection's rows; other collection rows retain sample values.

Local validation passed: checksum equals the supplied TC1 checksum; ZIP integrity; no resume states; five folds/218 non-overlapping held-out graphs per setting; identical fold memberships across all settings; best/last graph sets match; fixed settings agree; all checkpoints are present; original CSV means, last-epoch means, paired deltas and better/worse counts agree with per-graph JSONs; every fold used 64 configs/step. The earlier width-only archive's contents are byte-identical within the combined archive.

The bootstrap intervals are those produced by the cluster report; local verification did not rerun the bootstrap. Source and a full software freeze are not included in this result ZIP; use the recorded commit for source provenance and request a fuller environment record from the runner if needed. The earlier width-only ZIP and its rounded transcription are preserved unchanged.

## Analysis teammate: next steps

1. Pull `baseline`, fetch the combined LFS object, and verify `SHA256SUMS` following [README.md](README.md).
2. Import this account's **combined archive once**. Do not import its earlier width-only archive again; it is a historical subset, not an independent replicate.
3. Keep each account's original ZIP. The guide's `unzip -n` keeps the first same-named default run encountered. Record its originating account and regenerate paired comparisons against that selected reference; separate account runs need not be byte-identical.
4. Combine with the LR teammate's results using Part C2 of `TUNING_GUIDE.md`; report every setting and decide the final joint configuration. This handoff alone does not authorize extra jobs or assert the LR sweep is complete.
5. Confirm receipt/acceptance before the runner removes cluster outputs. The separate TGraph ablation work remains paused here.
