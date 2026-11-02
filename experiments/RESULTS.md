# Experiment results and milestone log

This document is the durable record of completed project milestones. Update it
after every meaningful data, training, validation, submission, or analysis
milestone. Local cross-validation results must not be described as Kaggle
leaderboard results.

## Current status

- **Current deliverable (clarified 2026-10-24):** finish training and prepare
  models, validation evidence, and component test predictions for a teammate
  to review and submit. Further tuning, Kaggle submission, and report completion
  are deferred from this workflow.

- **Current phase:** model analysis and experimentation (Phase 7).
- **Scope confirmed on 2026-10-24:** this workflow is responsible for all five
  collections, including `tile:xla`, `layout:nlp:random`, and
  `layout:nlp:default`; these are not delegated to teammates.
- **Repeatability experiment:** prepared but deferred by user preference while
  completing coverage of the remaining collections. No seed-43 run is confirmed.
- **Completed training:** XLA layout random/default, NLP layout random, and a
  learned tile baseline; XLA default inference-context and attention ablations
  are also recorded below.
- **Handoff package:** created and validated on TC1; download and delivery to
  the teammate remain unconfirmed. Exact NLP default metrics are included in
  the package summary but have not yet been transcribed into this document.
  The teammate will review the outputs and handle submission.
- **Primary baseline results:** graph-level CV Kendall tau is **0.4287** for
  `layout:xla:random` and **0.3321** for `layout:xla:default`.
- **First ablation result:** reevaluating the saved default checkpoints with an
  inference chunk of 64 raises graph-level CV tau to **0.3571** without
  retraining.
- **Current leading default run:** fresh training with evaluation chunk 64
  completed on 2026-10-24 with graph-level CV tau **0.3940**.

## Milestone 1 — TC1 environment and GPU verification

**Dates:** 2026-10-18 to 2026-10-20

The TC1 account and Slurm limits were verified before training:

| Item | Result |
|---|---|
| Cluster / partition | `CCDS-TC1` / `UGGPU-TC1` |
| QoS | `normal` |
| Account limit | 1 GPU, 20 CPUs, 64 GB RAM, 2 submitted jobs, 6-hour wall time |
| GPU | Tesla V100-PCIE-32GB |
| Driver | 580.173.02 |
| Conda environment | `~/.conda/envs/tpu` |
| Python | 3.10.22 |
| PyTorch | 2.14.1+cu126 |
| NumPy / pandas / SciPy | 2.2.6 / 2.3.3 / 1.15.3 |

- GPU probe job `68301` completed with exit code 0.
- PyTorch probe job `68305` completed with exit code 0.
- CUDA was available, the V100 capability was reported as `(7, 0)`, and a GPU
  calculation completed successfully.
- Batch jobs submitted using `sbatch` continue after an SSH disconnection.
- Because the account permits only one GPU in total, training lanes are run
  sequentially even though two jobs may be submitted.

## Milestone 2 — Data transfer and integrity checks

**Date:** 2026-10-20

| Collection | Train | Valid | Test | Total NPZ files | Disk usage |
|---|---:|---:|---:|---:|---:|
| `layout:xla:random` | 69 | 7 | 8 | 84 | 414 MB |
| `layout:xla:default` | 61 | 7 | 8 | 76 | 423 MB |

Both collection directories contain `sample_submission.csv`. The file has 895
lines: one header and 894 competition rows.

## Milestone 3 — Pipeline sanity checks

**Date:** 2026-10-22

### `layout:xla:random`

- Slurm job: `69166`
- Result: `CHECK OK`, exit code 0, wall time 1 minute 9 seconds.
- Grouped folds kept every model family within exactly one fold.
- Layout padding check passed with `LAYOUT_PAD_FIX=True`.
- Configuration ordering check passed.
- Learning test improved unseen-configuration tau and reported `LEARNS`.
- Estimated five-fold training time: approximately 3.5 GPU-hours.

### `layout:xla:default`

- Slurm job: `69167`
- Result: `CHECK OK`, exit code 0, wall time 27 seconds.
- Grouped folds, layout padding, and configuration ordering checks passed.
- Learning test reported `LEARNS`.
- Estimated five-fold training time: approximately 1.6 GPU-hours.

## Milestone 4 — Singleton sampler defect and correction

**Date:** 2026-10-22

The first random full-data job (`69168`) failed after loading because a graph
contained only one unique configuration after deduplication, while the sampler
forced a minimum sample size of two:

```text
ValueError: Cannot take a larger sample than population when replace is False
```

The sampler lower bound was changed from two to one in both XLA packages. The
pairwise loss already handles singleton samples without introducing a false
pair. Backups, a patch note, and code hashes were written into the remote
`out/` directories. This correction must remain in the durable source used for
all later runs.

## Milestone 5 — Full-data training and prediction

**Date:** 2026-10-22

### `layout:xla:random`

- Slurm job: `69172`
- Result: completed, exit code 0, wall time 2:04:08.
- Training: 300 epochs on all 76 train and validation graphs.
- Final training-graph tau: 0.9136. This is a training diagnostic, not a
  held-out or leaderboard score.
- Model: `out/model_full.pt`.
- Prediction: all eight test graphs ranked successfully.
- Output: `out/submission_full.csv`.
- Two CUDA allocation warnings occurred during prediction, but internal retries
  succeeded; prediction finished and the Slurm job exited normally.

### `layout:xla:default`

- Slurm job: `69207`
- Result: completed, exit code 0, wall time 1:02:49.
- Training: 300 epochs on all 68 train and validation graphs.
- Final training-graph tau: 0.0941. This unusually low diagnostic reinforced
  the need for held-out validation before model selection.
- Model: `out/model_full.pt`.
- Prediction: all eight test graphs ranked successfully.
- Output: `out/submission_full.csv`.

Each collection-specific submission replaces only its eight matching rows; the
remaining 886 rows retain the sample submission values.

## Milestone 6 — Five-fold grouped cross-validation

**Date:** 2026-10-23

Graphs were grouped by model family so related graphs could not be split across
training and validation. Overall results are computed at graph level. Because
fold sizes differ, the graph-count-weighted value is the primary fold aggregate.

### `layout:xla:random`

| Fold | Held-out graphs | Best epoch | Final tau | 95% interval |
|---:|---:|---:|---:|---:|
| 0 | 16 | 66 | 0.4167 | 0.316 to 0.519 |
| 1 | 15 | 120 | 0.4804 | 0.349 to 0.603 |
| 2 | 15 | 86 | 0.2677 | 0.134 to 0.402 |
| 3 | 15 | 94 | 0.4460 | 0.319 to 0.564 |
| 4 | 15 | 140 | 0.5334 | 0.383 to 0.676 |

- Unweighted fold mean: **0.4288**.
- Graph-count-weighted fold mean: **0.4287**.
- Direct mean over 76 held-out graph scores: **0.4287**.
- Non-positive graphs: **8/76**.
- Automatically selected prediction ensemble: folds 4, 1, 3, and 0.
- Output: `out/submission_folds.csv`, 895 lines.

Weakest held-out graphs:

| Graph | Fold | Tau |
|---|---:|---:|
| `resnet50_3d.2x2.bf16` | 2 | -0.1311 |
| `magenta` | 2 | -0.0612 |
| `mlperf_transformer` | 1 | -0.0048 |
| `mlperf_nmt_1_shard_batch_8` | 1 | 0.0000 |
| `mlperf_nmt_batch_8` | 2 | 0.0000 |
| `openai_v0_rnn_optimized` | 2 | 0.0000 |
| `mlperf_maskrcnn_batch_2` | 3 | 0.0000 |
| `openai_v0_rnn_natural` | 4 | 0.0000 |
| `inference_mlperf_ssd_1200_batch_1` | 3 | 0.0439 |
| `brax_es` | 2 | 0.0637 |

### `layout:xla:default`

| Fold | Held-out graphs | Best epoch | Final tau | 95% interval |
|---:|---:|---:|---:|---:|
| 0 | 14 | 132 | 0.3911 | 0.326 to 0.447 |
| 1 | 14 | 142 | 0.3079 | 0.191 to 0.405 |
| 2 | 14 | 68 | 0.2940 | 0.237 to 0.354 |
| 3 | 13 | 108 | 0.2681 | 0.177 to 0.365 |
| 4 | 13 | 116 | 0.3996 | 0.325 to 0.467 |

- Unweighted fold mean: **0.3321**.
- Graph-count-weighted fold mean: **0.3321**.
- Direct mean over 68 held-out graph scores: **0.3321**.
- Non-positive graphs: **1/68**.
- Automatically selected prediction ensemble: folds 4, 0, 1, and 2.
- Output: `out/submission_folds.csv`, 895 lines.

Weakest held-out graphs:

| Graph | Fold | Tau |
|---|---:|---:|
| `magenta_dynamic` | 1 | -0.2908 |
| `resnet50_3d.2x2.bf16` | 3 | 0.0210 |
| `unet3d` | 3 | 0.0629 |
| `mlperf_transformer` | 0 | 0.0955 |
| `mask_rcnn_resnet50.4x4.bf16.performance` | 2 | 0.1020 |
| `magenta` | 4 | 0.1041 |
| `inference_mlperf_ssd_1200_batch_1` | 3 | 0.1067 |
| `brax_es` | 1 | 0.1136 |
| `transformer.4x4.fp32.performance` | 1 | 0.1358 |
| `transformer_tf2_dynamic_shape` | 1 | 0.1426 |

### Initial interpretation

- Random has the stronger aggregate result but greater fold variation
  (`0.2677` to `0.5334`) and more non-positive graphs.
- Default is weaker overall but more consistently positive across graphs.
- `resnet50_3d`, `magenta`, `mlperf_transformer`, inference SSD, and `brax_es`
  recur among difficult cases, suggesting family-level generalization problems
  rather than a single corrupt fold.
- Selecting models solely by their held-out fold score is not necessarily
  justified: a low fold score may reflect a harder validation composition, not
  an inferior trained model. Compare the current top-four ensemble with an
  all-five ensemble as a prediction-sensitivity ablation.

## Analysis artifacts

The reusable analyzer is `scripts/analyze_tgraph_cv.py`. For each collection it
creates:

- `out/analysis/cv_fold_summary.csv`
- `out/analysis/cv_graph_scores.csv`
- `out/analysis/cv_summary.json`

Remote artifacts should be copied into:

- `experiments/results/layout_xla_random/`
- `experiments/results/layout_xla_default/`

The remote training source snapshots should be retained as:

- `experiments/baselines/tpu_xla_random.py`
- `experiments/baselines/tpu_xla_default.py`

## Milestone 7 — Baseline implementation audit and ablation priority

**Date:** 2026-10-23

The exact TC1 training sources, fold metadata, graph-level scores, and fold logs
were copied into `experiments/baselines/` and `experiments/results/`. The two
collection implementations are identical except for the collection name and
`CONFIGS_PER_GRAPH` (128 for random and 64 for default).

Baseline implementation details:

- deterministic seed 42 and five model-family-grouped folds;
- deduplication retains the minimum runtime for duplicate configurations;
- one-hop graph pruning around configurable nodes;
- 256 hidden units, two graph blocks, opcode/layout/configuration embeddings,
  instance normalization, self-attention, and cross-configuration attention;
- fixed-margin pairwise ranking loss with AdamW and cosine decay;
- best checkpoint selected every two epochs using at most 1,000 validation
  configurations per graph;
- final evaluation uses 3,000 configurations, ten shuffled passes, and chunks
  of 128 configurations.

The audit identified an inference-context mismatch: random trains with 128
configurations per graph and evaluates in chunks of 128, whereas default trains
with 64 configurations per graph but evaluates and predicts in chunks of 128.
Because cross-configuration attention explicitly mixes candidates within each
chunk, chunk size can change scores and rankings. This is the highest-priority
ablation and can first be tested by re-evaluating existing checkpoints without
retraining.

Supporting diagnostics:

- The 68 graphs shared by both collections have a moderate Pearson correlation
  of approximately 0.528 between their held-out tau values.
- Seven graphs score at most 0.15 in both collections: `magenta_dynamic`,
  `resnet50_3d.2x2.bf16`, `magenta`, `mlperf_transformer`, `unet3d`,
  `inference_mlperf_ssd_1200_batch_1`, and `brax_es`.
- Default fold 2 peaked around epoch 68 and then became unstable: its ordinary
  validation tau fell from +0.2826 at epoch 68 to -0.1872 at epoch 150 even as
  the pairwise training loss continued to decrease. The saved best checkpoint
  protected the final CV score, but the trajectory and weak full-data training
  diagnostic warrant investigation.

Prioritized ablation sequence:

1. Reproduce default checkpoint evaluation with chunk 128, then re-evaluate the
   same checkpoints with chunk 64. This validates the reevaluation tool and
   isolates inference context without retraining.
2. If chunk 64 materially improves paired graph-level results, rerun controlled
   default folds with training and evaluation context aligned at 64 before a
   full five-fold confirmation.
3. Ablate cross-configuration attention, which should remove the principal
   source of chunk-context dependence.
4. Compare fixed and proportional pairwise margins only after the context-size
   issue is resolved.
5. Treat top-four versus all-five test ensembling as a sensitivity analysis;
   do not claim one is better from fold headline scores alone.

The non-destructive checkpoint evaluator is
`scripts/reevaluate_tgraph_cv.py`. It writes separate
`reeval_eval_chunk_<N>.json` files and does not modify checkpoints or existing
fold results.

## Milestone 8 — Default inference-context ablation

**Date:** 2026-10-23  
**Slurm job:** `69334`  
**State:** completed, exit code 0, wall time 51:49

The five saved default fold checkpoints were reevaluated first with the
original evaluation chunk of 128, then with a chunk of 64 to match the number
of configurations used per graph during training. No checkpoint was retrained
or overwritten.

| Fold | Chunk 128 tau | Chunk 64 tau | Difference |
|---:|---:|---:|---:|
| 0 | 0.3911 | 0.4119 | +0.0208 |
| 1 | 0.3079 | 0.3241 | +0.0162 |
| 2 | 0.2940 | 0.3356 | +0.0416 |
| 3 | 0.2681 | 0.2936 | +0.0255 |
| 4 | 0.3996 | 0.4201 | +0.0205 |
| **All held-out graphs** | **0.3321** | **0.3571** | **+0.0250** |

The chunk-128 run exactly reproduced every saved fold result, validating the
reevaluation procedure. Chunk 64 improved all five folds and produced an
absolute graph-level gain of approximately 0.0250 (about 7.5% relative to the
baseline mean). This supports the hypothesis that matching training and
inference configuration context matters when cross-configuration attention is
enabled.

The paired comparison across all 68 held-out graphs found:

- mean delta: **+0.02501**;
- median delta: **+0.01726**;
- bootstrap 95% interval for the mean delta: **+0.01870 to +0.03171**;
- improved / harmed / tied graphs: **61 / 7 / 0**;
- two-sided sign-test p-value: approximately **7.39e-12**.

The improvement is therefore broad rather than being caused by one or two
outlier graphs. The largest gains were on
`inception_v2_batch_128_train` (+0.1065),
`resnet_v1_50_official_batch_32_bf16` (+0.0995), and
`transformer.4x4.fp16` (+0.0886). The largest regression was on
`mask_rcnn_resnet50.4x4.bf16.performance` (-0.0283).

This is a paired checkpoint reevaluation, not a full training ablation. The
checkpoints were originally selected using chunk-128 validation. The next
analysis should compute paired per-graph changes and preserve a separate
chunk-64 test prediction before deciding whether the checkpoint-selection run
must be repeated with aligned evaluation.

## Milestone 9 — Aligned-context training: first three folds complete

**Date:** 2026-10-23  
**Remote directory:** `~/tpu_xla_default_eval64`

The sequential chain completed folds 0, 2, and 4 with
`CONFIGS_PER_GRAPH=64` and `EVAL_CHUNK=64`. The queue was empty at 23:07.

| Fold | Job | Best epoch | Final tau | 95% interval |
|---:|---:|---:|---:|---:|
| 0 | 69343 | 114 | 0.4457 | 0.347 to 0.527 |
| 2 | 69347 | 102 | 0.3407 | 0.267 to 0.422 |
| 4 | 69353 | 150 | 0.4765 | 0.406 to 0.537 |

These results exceed the corresponding original baseline and checkpoint-only
chunk-64 reevaluation scores. Folds 1 and 3 remain pending; an overall five-fold
score cannot yet be reported. Fold 4 selected the last epoch, which is worth
recording but does not by itself justify extending training.

The copied `status.sh` initially displayed the original baseline directory
because its working directory was hard-coded. Its remote experimental copy
was corrected to use the directory containing the script.

## Milestone 10 — Aligned-context five-fold run and prediction complete

**Date:** 2026-10-24  
**Remote directory:** `~/tpu_xla_default_eval64`

All five folds completed. Final job `69369` completed with exit code 0 in
56:21, including ensemble prediction. All five completion JSON files exist,
and `out/submission_folds.csv` has 895 lines.

| Fold | Job | Best epoch | Final tau | 95% interval |
|---:|---:|---:|---:|---:|
| 0 | 69343 | 114 | 0.4457 | 0.347 to 0.527 |
| 1 | 69357 | 134 | 0.3244 | 0.234 to 0.407 |
| 2 | 69347 | 102 | 0.3407 | 0.267 to 0.422 |
| 3 | 69369 | 110 | 0.3881 | 0.285 to 0.488 |
| 4 | 69353 | 150 | 0.4765 | 0.406 to 0.537 |

| Default experiment | Mean graph tau |
|---|---:|
| Original training and chunk-128 evaluation | 0.3321 |
| Original saved checkpoints reevaluated at chunk 64 | 0.3571 |
| Fresh training and chunk-64 checkpoint selection/evaluation | **0.3940** |

The fresh run improves by approximately +0.0619 over the original baseline
and +0.0369 over the checkpoint-only reevaluation. These are rounded values
from the logs; exact aggregates and paired graph changes remain to be computed
from the downloaded metadata. Every fold improved over both earlier variants.

The new training losses differ from the original run, so this fresh-run gain
cannot be attributed solely to checkpoint selection. Training was seeded but
was not configured for deterministic GPU execution. The original-checkpoint
reevaluation remains the cleaner isolation of inference chunk size.

The test ensemble uses folds **4, 0, 3, and 2**. Its output replaces the eight
default XLA rows; the other 886 competition rows retain sample values. The
0.3940 score is held-out single-model-per-fold CV, not a measured validation
score for the four-model ensemble or a Kaggle leaderboard score.

## Milestone 11 — Exact aligned-run comparison and local artifact validation

**Date:** 2026-10-24

The aligned-run source, all five completion files, logs, component predictions,
and submission were downloaded. The source matches the original default source
byte for byte; the evaluation override was supplied by the batch command.
Exact graph-level CV mean: **0.3939815926** over 68 graphs, including one
non-positive graph.

| Comparison | Mean paired gain | Improved / harmed | Graph-bootstrap 95% interval |
|---|---:|---:|---:|
| Fresh eval64 vs original eval128 | +0.061916 | 51 / 17 | +0.03259 to +0.09075 |
| Fresh eval64 vs saved-checkpoint eval64 | +0.036910 | 50 / 18 | +0.00907 to +0.06337 |

The largest regression against the original baseline was
`mask_rcnn_batch_4_bf16_img1408` (-0.4206). RetinaNet variants regressed by
approximately 0.222. The largest improvement was
`inception_v2_batch_128_train` (+0.4026). Preserve both variants: the stronger
aggregate does not imply universal graph-level improvement.

These bootstrap intervals resample graphs independently. Related graphs and
shared fold models induce dependence, and checkpoint selection uses the same
held-out folds. Treat these intervals as descriptive uncertainty, not a
family-independent or untouched-test significance claim. Repeat-seed
variability has not yet been measured.

Validation of downloaded predictions confirmed 894 unique submission IDs,
eight default XLA component rows, complete zero-based index permutations within
those rows, and matching predictions between the component and submission CSVs.
Permutation lengths were not independently checked against the remote NPZ
configuration counts because the NPZ files are not in this local artifact set.

Reproducible paired-comparison artifacts are saved under
`experiments/results/layout_xla_default_eval64/` with prefixes
`fresh64_vs_original128` and `fresh64_vs_saved64`. They were generated using
`scripts/compare_tgraph_reevaluations.py`.

## Milestone 12 — Cross-configuration attention ablation: first fold

**Date:** 2026-10-24  
**Remote directory:** `~/tpu_xla_default_no_cross`

The ablation uses `CROSS_ATTN=False` and `EVAL_CHUNK=64`. Fold 0 job `69374`
completed with exit code 0 in 35:04 and selected epoch 120. Its final held-out
tau was **0.3046**, with a reported 95% interval of **0.211 to 0.394**.
The aligned attention-enabled comparator scored **0.4457** on this fold:
the observed change is **-0.1411**. Epoch training time fell from approximately
10 seconds to 8 seconds. This is partial evidence of an accuracy/runtime
tradeoff; remaining folds are required before making an aggregate conclusion.

Fold 2 was automatically submitted as job `69378` and was running at epoch 32
at 01:55. Fold 4 will follow in the same sequential chain. Folds 1 and 3 have
not yet been submitted for this ablation.

## Milestone 13 — Attention ablation: folds 0, 2, and 4 complete

**Date:** 2026-10-24

All three completion files exist and the queue is empty. The sequential chain
finished at approximately 03:07.

| Fold | No-cross job | Attention enabled tau | Attention disabled tau | Change |
|---:|---:|---:|---:|---:|
| 0 | 69374 | 0.4457 | 0.3046 | -0.1411 |
| 2 | 69378 | 0.3407 | 0.2306 | -0.1101 |
| 4 | 69388 | 0.4765 | 0.2987 | -0.1778 |

Fold 2 selected epoch 92, with final interval 0.114 to 0.356. Fold 4 selected
epoch 114, with final interval 0.206 to 0.392. Removing cross-configuration
attention reduced performance on each completed fold. Finish folds 1 and 3
before reporting a five-fold aggregate; the attention-enabled aligned run
remains the leading default candidate.

## Milestone 14 — Cross-configuration attention ablation complete

**Date:** 2026-10-24  
**Remote directory:** `~/tpu_xla_default_no_cross`

All five fold completion files exist and the final log reports `PREDICT DONE`.
The queue is empty. Final job accounting and exact per-graph metadata remain
to be collected locally.

| Fold | Job | Best epoch | No-cross tau | Aligned attention-enabled tau | Change |
|---:|---:|---:|---:|---:|---:|
| 0 | 69374 | 120 | 0.3046 | 0.4457 | -0.1411 |
| 1 | 69410 | 64 | 0.2619 | 0.3244 | -0.0625 |
| 2 | 69378 | 92 | 0.2306 | 0.3407 | -0.1101 |
| 3 | 69413 | 112 | 0.1814 | 0.3881 | -0.2067 |
| 4 | 69388 | 114 | 0.2987 | 0.4765 | -0.1778 |

Weighting by held-out graph counts (14, 14, 14, 13, 13), the approximate
aggregate is **0.2559**, compared with **0.3940** for the aligned
attention-enabled run: an absolute reduction of approximately **0.1381**.
This calculation uses rounded logged fold scores. Every fold regressed, so
the observed speed gain does not justify selecting the no-cross model on
validation accuracy. Cross-configuration attention remains enabled in the
leading default candidate. This is a single-seed architecture ablation;
it does not establish the effect over independent repeated training runs.

Final fold 1 interval: 0.167 to 0.354. Final fold 3 interval: 0.053 to 0.311.
The no-cross prediction ensemble uses folds 0, 4, 1, and 2 and writes its own
`out/submission_folds.csv`. It replaces eight default collection rows.

## Milestone 15 — Exact attention-ablation comparison and artifact validation

**Date:** 2026-10-24

Downloaded completion metadata yields an exact no-cross graph mean tau of
**0.2559007883** over 68 graphs. Relative to the aligned attention-enabled
run (**0.3939815926**), the paired comparison shows:

- mean change: **-0.1380808043**;
- median change: **-0.1091233172**;
- improved / harmed / tied graphs: **12 / 56 / 0**;
- graph-bootstrap 95% interval for mean change: **-0.18142 to -0.09819**;
- non-positive graph scores: **6**, compared with **1** with attention enabled.

The largest regression was `ncf.2x2.fp32`, from +0.55839 to -0.39763
(change -0.95602). The strongest improvement was
`inception_v2_batch_8_train` (+0.1575). Both source snapshots are identical;
all five no-cross logs confirm `EVAL_CHUNK=64` and `CROSS_ATTN=False` overrides.

Downloaded prediction checks passed: 894 unique submission IDs, eight default
component rows, complete zero-based index permutations, and component rows
matching their submission entries. NPZ configuration counts are not included
in this local verification.

The paired comparison files are
`experiments/results/layout_xla_default_no_cross/no_cross_vs_aligned_summary.json`
and `no_cross_vs_aligned_graph_deltas.csv`. Bootstrap intervals assume
independent graph resampling; the family and shared-model dependence caveats
from Milestone 11 also apply here.

**Decision:** retain `CROSS_ATTN=True` and `EVAL_CHUNK=64` for the leading
default candidate. Preserve the no-cross run as a completed negative
architecture ablation for the report. Random remains at its validated
baseline configuration, with CV tau approximately 0.4287.

## Repeatability experiment prepared — independent training seed

**Date:** 2026-10-24

`scripts/prepare_tgraph_seed_repeat.py` prepares a fresh experiment directory
without modifying the archived sources. It introduces `TRAIN_SEED` for model
initialization and epoch configuration sampling. Existing `SEED=42` still
controls graph-family fold assignment and fixed in-memory data subsampling.
The planned repeat uses `TRAIN_SEED=43` and `EVAL_CHUNK=64`, retaining
cross-configuration attention.

The generator checks exact source anchors, parses the generated Python, and
records source hashes. The training variant writes
`out/split_and_seed_manifest.json` with graph assignments and actual seeds,
and refuses to reuse that directory if the manifest settings change.
Local checks confirmed unchanged `family()` and `make_folds()` syntax trees
and unchanged fixed data-sampling calls. GPU training has not yet run for this
variant. Its default `TRAIN_SEED=42` preserves the baseline seed semantics;
the repeat must explicitly set `TRAIN_SEED=43`.

## Milestone 16 — Remaining collection data located and inventoried

**Date:** 2026-10-24  
**Local raw root:**
`/Users/ngvanthang/University/Year-4/Sem-1/SC4000/data/npz_all/npz`

File counts and compressed NPZ sizes were inspected directly:

| Collection | Train | Valid | Test | Total compressed size |
|---|---:|---:|---:|---:|
| `tile:xla` | 5709 | 676 | 844 | 176.7 MiB |
| `layout:nlp:random` | 207 | 20 | 17 | 2598.3 MiB |
| `layout:nlp:default` | 198 | 20 | 17 | 2271.3 MiB |

The sample submission is at
`/Users/ngvanthang/University/Year-4/Sem-1/SC4000/data/sample_submission.csv`.
Representative ZIP/NPY headers confirmed tile configuration features of width
24 and NLP configuration tensors with final dimension 18. A representative
NLP training tensor has shape `(100040, 121, 18)` and float32 storage, requiring
streaming rather than unrestricted whole-array loading. Only metadata and
headers were read; no test runtime values were used.

The planned shared TC1 data root is `~/SC4000/data/npz`. Availability there
remains unconfirmed until transfer and remote counts are checked. Local Python
currently lacks NumPy, so numerical baseline execution will use the existing
TC1 environment until a local environment is available.

## Transfer checkpoint — tile verified on TC1; NLP pending

**Date:** 2026-10-24

Remote counts under `~/SC4000/data/npz/tile/xla` match the local inventory:
5,709 train, 676 valid, and 844 test files. File-count verification passed;
content checksums have not been compared.

The expected `layout/nlp/random/{train,valid,test}` and
`layout/nlp/default/{train,valid,test}` directories were absent under the
shared TC1 root. The reported zeros came from missing directories, not empty
verified datasets. NLP transfer or destination-path correction remains pending.

## Milestone 17 — All remaining collections verified on TC1

**Date:** 2026-10-24

Remote file counts now match the local inventory for all remaining collections:

| Collection | Train | Valid | Test |
|---|---:|---:|---:|
| `tile:xla` | 5709 | 676 | 844 |
| `layout:nlp:random` | 207 | 20 | 17 |
| `layout:nlp:default` | 198 | 20 | 17 |

The shared remote root is `~/SC4000/data/npz`. These are file-count checks,
not full checksums. All five collections are now within this workflow's
scope, with the remaining three datasets available for baseline development.

`scripts/tile_diagnostics.py` was prepared to evaluate candidate-index order
and 20 seeded random top-five selections per validation graph. It hashes graph
structure/features to report all validation graphs, graphs without a training
twin, and graphs with a training twin separately. It reads only train/valid
data. Both raw-runtime and normalized-runtime scores are output while the
competition normalization convention remains to be verified. No learned
tile model has been trained by this step. Local syntax checks passed;
numerical execution awaits the TC1 NumPy environment.

## Milestone 18 — Tile diagnostic baseline reproduced

**Date:** 2026-10-24  
**Slurm job:** `69417`  
**Result:** completed, exit code 0, wall time 23 seconds  
**Source SHA-256:** `ce6eb2da990ee1ccac9a9cc370ba321330b321086b4f24d3280da992939c712a`

The diagnostic hashed 5,709 training graphs, finding 4,267 distinct graph
hashes. Of 676 validation graphs, 132 have a byte-identical training graph
and 544 do not. Random selection uses 20 seeded top-five samples per graph.

| Validation subset | Graphs | Normalized index-order score | Normalized random score |
|---|---:|---:|---:|
| All | 676 | 0.9762047280 | 0.4431069866 |
| No train twin | 544 | 0.9779397827 | 0.3661111550 |
| Train twin | 132 | 0.9690541996 | 0.7604231410 |

| Validation subset | Raw index-order score | Raw random score |
|---|---:|---:|
| All | 0.9761172224 | 0.4430624939 |
| No train twin | 0.9778429872 | 0.3659787996 |
| Train twin | 0.9690049793 | 0.7607407494 |

The all-graph normalized index-order slowdown is **0.0237952720**, reproducing
the earlier reported tile index baseline. The previously reported learned
ExtraTreesLite result has not been reproduced. Near-identical raw and
normalized scores do not settle the official normalization convention, which
remains to be verified before final scoring claims.

Strong index-order performance also holds in the no-train-twin subset, so
train/validation graph duplication alone does not explain the ordering effect.
This is a candidate-order diagnostic and must not be treated as evidence that
index-based prediction will generalize to hidden test graphs. No learned tile
model has yet been trained; no test runtimes were read by this diagnostic.

Remote artifacts:

- `~/SC4000/outputs/tile_diagnostics/tile_diagnostics.json`
- `~/SC4000/outputs/tile_diagnostics/tile_validation_graphs.csv`
- `~/SC4000/outputs/tile_diagnostics/job_69417.out`
- `~/SC4000/outputs/tile_diagnostics/job_69417.err`

## Tile learned baseline prepared — pooled graph/configuration MLP

**Date:** 2026-10-24

The diagnostic JSON, per-graph CSV, and logs were downloaded into
`experiments/results/tile_diagnostics/`.
`scripts/train_tile_baseline.py` now provides an original learned baseline:

- signed-log configuration features (24 dimensions), pooled node-feature
  means/maxima, opcode frequency features, and node/edge counts;
- a small two-branch MLP, trained using graph-weighted smooth-L1 regression
  on log normalized runtimes centered within each training graph;
- training-only feature standardization; candidate indices are not inputs;
- official train/valid separation, separate twin-free results, and checkpoint
  selection by twin-free normalized validation score;
- raw and normalized-runtime validation scores retained while the official
  normalization convention remains unresolved;
- best checkpoint, per-graph predictions, evaluation history, source hash, and
  a candidate-permutation consistency check saved for reproducibility.

Syntax checks passed locally. Numerical execution is pending on TC1. The first
run must use `--smoke`, which evaluates only 32 training and eight validation
graphs for one epoch; smoke results are not reportable full-data scores.

## Milestone 19 — Learned tile baseline smoke test passed

**Date:** 2026-10-24  
**Slurm job:** `69419`  
**Result:** completed, exit code 0, wall time 10 seconds  
**Source SHA-256:** `72e487eba71f38e193fef6924cd3b0a842ee1c42308eb1207afc69693de9aa46`

The pooled-graph/configuration MLP trained for one epoch on 32 training graphs
and evaluated eight validation graphs using CUDA. Training loss was 0.18382.
The eight-graph normalized validation score was 0.93619; this is only a smoke
test result and is not comparable with the full 676-graph diagnostic baseline.
Checkpoint saving and the final summary completed. The candidate-permutation
check returned a maximum score difference of **0.0**.

The next run will use all 5,709 training graphs, all 676 validation graphs,
20 epochs, and validation every five epochs. Model selection uses the
544 validation graphs without an identical training graph.

## Milestone 20 — Full learned tile baseline trained and validated

**Date:** 2026-10-24  
**Slurm job:** `69420`  
**Result:** completed, exit code 0, wall time 1:07  
**Source SHA-256:** `72e487eba71f38e193fef6924cd3b0a842ee1c42308eb1207afc69693de9aa46`

The MLP trained on 5,709 graphs for 20 epochs. Each epoch took approximately
1.3 seconds after initial setup. Validation used all 676 official validation
graphs; epoch 15 was selected using the 544 no-training-twin validation graphs.
The candidate-permutation consistency check again returned **0.0** maximum
score difference. No tile test predictions have yet been generated.

| Validation subset | Learned raw score | Learned normalized score | Index normalized score | Random normalized score |
|---|---:|---:|---:|---:|
| All 676 graphs | 0.9653731051 | 0.9651387272 | 0.9762047280 | 0.4431069866 |
| No train twin (544) | 0.9610349952 | 0.9608660725 | 0.9779397827 | 0.3661111550 |
| Train twin (132) | 0.9832513759 | 0.9827472438 | 0.9690541996 | 0.7604231410 |

The learned model exceeds random selection but trails index order by
**0.0110660008** on all validation graphs and **0.0170737102** on the
no-training-twin subset. It improves on index order within the training-twin
subset. This completes a learned tile baseline, but does not resolve whether
candidate ordering is reliable for hidden test graphs or establish a final
tile model choice. Raw/normalized metric convention remains pending official
verification. The archived ExtraTreesLite report has still not been reproduced.

Normalized all-graph validation by evaluated epoch: epoch 5 **0.960174**,
epoch 10 **0.963364**, epoch 15 **0.965139**, epoch 20 **0.961860**.
The selected checkpoint is
`~/SC4000/outputs/tile_mlp_baseline_seed42/model_best.pt`, alongside
`run_summary.json`, `best_validation.json`, `history.json`, and
`validation_graphs_best.csv`.

## NLP layout baseline preparation

**Date:** 2026-10-24

The full tile checkpoint and supporting artifacts have been copied locally to
`experiments/results/tile_mlp_baseline_seed42/`.

`scripts/prepare_nlp_layout.py` prepares fresh NLP experiments from the archived
XLA layout implementation, links shared data, records source hashes and data
counts, and creates a directory-relative status script. Existing run
directories are rejected. Intended settings are:

| NLP collection | Configurations per graph | Evaluation chunk | Planned CV epochs |
|---|---:|---:|---:|
| random | 128 | 128 | 100 |
| default | 64 | 64 | 100 |

Core loader, feature construction, graph model, family grouping, and evaluation
definitions were checked to remain unchanged using syntax-tree comparisons.
The singleton-sampler correction must be present in the source. The stale
two-parallel-fold message is corrected to reflect the one-GPU account limit.
The 100-epoch schedule is provisional until smoke-test timing is available;
no NLP model has been trained yet. Run the random collection check first to
inspect padding assumptions, memory, unseen-configuration learning, and speed.

## Milestone 21 — NLP random pipeline check passed

**Date:** 2026-10-24  
**Slurm job:** `69421`  
**Result:** completed, exit code 0, wall time 38 seconds  
**Adapted source SHA-256:** `d2834ef8c4d8092fdb8fac0ed37b8d1c7dfa6b176d356b123310a7a73a537ae0`

The random NLP experiment was prepared at `~/tpu_layout_nlp_random`, with
207 train, 20 validation, and 17 test graphs. Five family-grouped folds contain
45, 48, 46, 44, and 44 graphs across 42 grouping-key families. All members of
each grouping key were assigned to one fold.

The check loaded 12 small graphs and the largest graph successfully:

- layout padding beyond rank was zero in 100% of checked slots;
- `LAYOUT_PAD_FIX=True` and configuration ordering checks passed;
- model size: 794,719 parameters;
- largest checked graph after pruning: 2,850 nodes, with 128 configurations
  per training step;
- sampled configuration RAM: approximately 0.3 GB for the checked subset,
  not a whole-training memory estimate;
- the 150-step learning test reduced loss from 0.992 to 0.213;
- unseen-configuration tau improved from approximately 0.02/0.07/0.01/0.02
  to 0.83/0.81/0.87/0.87 on the four small graphs.

The check estimated 25 seconds per epoch and approximately 3.4 GPU-hours
for five 100-epoch folds. This is a rough training estimate; loading,
validation, final evaluation, prediction, and queue time can increase elapsed
time. Proceed with sequential folds 0, 2, and 4 first, then 1 and 3. No
full-dataset held-out NLP performance has been measured yet.

## Milestone 22 — NLP random five-fold training completion files confirmed

**Date:** 2026-10-24  
**Remote directory:** `~/tpu_layout_nlp_random`

All five `out/done_fold*.json` files are present. Their reported timestamps are
12:26 (fold 0), 16:40 (fold 1), 13:31 (fold 2), 17:46 (fold 3), and 14:35
(fold 4). The first sequential chain used jobs 69422, 69427, and 69438 and
reported exit code 0 for each fold. Later-chain job IDs, exact fold scores,
graph-weighted aggregate, final job accounting, and prediction completion
remain to be collected. Completion files are written before ensemble
prediction, so they do not alone establish that submission generation finished.

## Milestone 23 — NLP random validation and ensemble prediction complete

**Date:** 2026-10-24  
**Remote directory:** `~/tpu_layout_nlp_random`

The final log reports a graph-level CV mean of **0.9109** across all **227**
held-out graphs and `PREDICT DONE`. The queue was empty at 17:52. The output
`out/submission_folds.csv` contains 895 lines. Each fold checkpoint is evaluated
using up to 3,000 configurations and ten shuffled evaluation passes.

| Fold | Held-out graphs | Best epoch | Final tau | Reported 95% interval |
|---:|---:|---:|---:|---:|
| 0 | 45 | 96 | 0.9677 | 0.962 to 0.973 |
| 1 | 48 | 76 | 0.7982 | 0.742 to 0.853 |
| 2 | 46 | 100 | 0.9622 | 0.954 to 0.970 |
| 3 | 44 | 100 | 0.9316 | 0.901 to 0.957 |
| 4 | 44 | 90 | 0.9015 | 0.871 to 0.929 |

The prediction ensemble uses folds **0, 2, 3, and 4**. Fold 1 has the weakest
validation score and is excluded by the current selection rule, which remains
subject to fold-difficulty confounding. The CV aggregate measures individual
held-out fold models; it is not a directly measured validation score for the
four-model ensemble. The grouping-key integrity check passed, but a broader
semantic-family leakage audit is still a separate consideration.

This component supplies predictions for the **17 NLP random test graphs**;
the other submission rows retain sample values. Exact per-graph metadata,
source, checkpoint backup, and final job accounting remain to be collected.
No Kaggle leaderboard score has been measured.

## Milestone 24 — NLP default pipeline check passed

**Date:** 2026-10-24  
**Slurm job:** `69476`  
**Result:** completed, exit code 0, wall time 37 seconds

The experiment at `~/tpu_layout_nlp_default` contains 198 training, 20 validation,
and 17 test graphs. Family-grouped fold sizes are 43, 43, 43, 45, and 44 across
42 grouping-key families. Grouping-key integrity, layout padding
(`LAYOUT_PAD_FIX=True`), and configuration ordering checks passed.

The 794,719-parameter model fits 64 configurations per step for the largest
checked graph (2,850 nodes after pruning). The learning check reduced loss
from 0.998 to 0.453 and improved unseen-configuration tau from roughly
0.02–0.03 to 0.47–0.60 on four small graphs. These are smoke-test diagnostics,
not held-out full-dataset CV scores.

The check estimates 14 seconds per epoch, or approximately 2.0 GPU-hours of
training for five 100-epoch folds. Loading, validation, prediction, and queue
time add overhead. Proceed with the sequential 0/2/4 chain, then 1/3.

## Milestone 25 — NLP default five-fold training and prediction complete

**Date:** 2026-10-24  
**Remote directory:** `~/tpu_layout_nlp_default`

All five completion files exist. The logs show successful sequential handoffs
through jobs 69477 (fold 0), 69480 (fold 2), 69486 (fold 4), 69503 (fold 1),
and 69523 (fold 3). Every displayed fold completion reports exit code 0.
The final log reports `PREDICT DONE` for all 17 test graphs. The selected
ensemble is **folds 2, 4, 1, and 3**. At 22:33 the queue was empty.

The collection-specific submission is
`~/tpu_layout_nlp_default/out/submission_folds.csv`. It replaces 17 of 894
sample rows. Exact CV aggregate, per-fold headline scores, line count, and
final accounting still need to be collected; no scores are inferred from
the selected fold order.

Training is complete for all five collections. Tile prediction remains.
`scripts/predict_tile_baseline.py` was prepared to load the saved epoch-15
MLP and rank the 844 tile test graphs using only configuration and graph
features. It never accesses test runtime arrays, validates sample IDs and
top-five index uniqueness/ranges, and writes a component CSV plus a sample
submission with the tile rows replaced. Local syntax checks passed; TC1
numerical execution is pending.

## Tile prediction defect — short candidate lists

**Date:** 2026-10-24  
**Failed prediction job:** `69531`, exit code 1, wall time 7 seconds

The predictor incorrectly required at least five configurations per test
graph. Inspection of local NPZ configuration headers confirms 16 of 844 tile
test graphs contain only 2–4 candidates, including
`1801aa06ea4a78e54823fdb1a2d33a59` with three. No test runtimes were read.
The failure occurred before output files were written and did not change the
trained checkpoint.

`scripts/predict_tile_baseline.py` now selects and validates
`min(5, n_configs)` distinct in-range candidate indices, rejects only empty
candidate arrays, and records short graphs in `prediction_summary.json`.
Local syntax and short-list index-count checks passed. Numerical rerun on TC1
is pending. The sample submission uses `0;1;2;3;4` even for the three-candidate
example; this placeholder does not establish a valid index range or prove
submission-parser acceptance of short rows. Flag this format detail in the
teammate handoff for verification before Kaggle submission.

## Milestone 26 — Tile prediction completed; all five components available

**Date:** 2026-10-24  
**Slurm job:** `69532`  
**Result:** completed, exit code 0, wall time 13 seconds  
**Predictor SHA-256:** `845c6aca40561dfec19369a49334fe849974fe4e4b0c730c34fb611f458165e7`  
**Checkpoint SHA-256:** `25447cd78702b24083407d1fffcf9a2da744719d3366e0b082d69457809ed08b`

The saved epoch-15 learned tile model predicted all **844** test graphs.
`prediction_summary.json` confirms **894** rows in its collection-specific
submission, **50** unchanged sample rows, and `test_runtime_labels_read=false`.
The summary lists all 16 graphs with fewer than five candidate configurations;
their predictions contain only available, unique, in-range indices.

All five collections now have trained models and component predictions.
No further training is required for the requested teammate handoff.

`scripts/package_teammate_handoff.py` was prepared to collect the selected
XLA random, aligned XLA default, NLP random, NLP default, and learned tile
runs. It checks joint sample-ID coverage and per-component index structure,
includes all layout fold checkpoints plus the tile checkpoint, fold metrics,
available histories/logs, matching source, effective evaluation chunk settings,
and the environment freeze when present. It generates a README, exact metric
summary, SHA-256 file manifest, and a tar.gz archive. The package flags the
short tile rows and unresolved tile normalization convention for review before
submission. Local syntax checks passed; packaging on TC1 is pending.

## Milestone 27 — Teammate handoff archive packaged successfully

**Date:** 2026-10-24  
**Slurm job:** `69534`  
**Result:** completed, exit code 0, wall time 8 seconds

The packager verified joint component coverage of **894 unique submission
IDs** and created:

`~/SC4000/outputs/teammate_handoff_20261024.tar.gz`

Reported compressed size: **57.7 MiB** (approximately 58 MB in `ls -lh`).
The package includes the five component prediction CSVs, selected experiment
sources, all five fold checkpoints for each layout collection, the learned
tile checkpoint, validation metadata, available histories/logs, environment
freeze when present, a README, an exact results summary, and SHA-256 manifest.
The archive has not yet been confirmed downloaded or delivered. A combined
Kaggle submission was not generated, and no leaderboard score is claimed.

The requested training, prediction, and packaging workflow is complete on TC1.
The teammate should review the documented format and metric caveats before
assembling and submitting the competition CSV.

## Next milestone

1. Download the archive locally and pass it to the teammate.
2. The teammate should read `README.md`, review `results_summary.json`, and
   merge the five component CSVs by ID for submission.

