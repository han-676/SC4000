# A-series ablation: layout:nlp:default

Identity: source_hash `b15b0032af61` | data_manifest_hash `74fea5f40202` | fold_hash `c5fb80bca4d6` | eval_hash `e1c0a8a58e39`
Graphs: 218 held-out graphs, 42 families (from fold_manifest.csv). Bootstrap: 10,000 resamples; tie = |Δ| < 0.0001.
Missing mandatory variants (planned, not results): none

## A0 seed variation (training seed only; descriptive)

- a0_full (TRAIN_SEED 42): mean τ 0.5383
- a0_seed1 (TRAIN_SEED 1): mean τ 0.5395
- a0_seed2 (TRAIN_SEED 2): mean τ 0.5421
- mean of seeds 0.5400, range 0.0038

| pair | mean Δ | 95% family CI | graph CI | better/worse/tied |
|---|---:|---|---|---|
| a0_full − a0_seed1 | -0.0012 | [-0.0086, +0.0056] | [-0.0058, +0.0032] | 114/102/2 |
| a0_full − a0_seed2 | -0.0038 | [-0.0075, -0.0003] | [-0.0073, -0.0007] | 100/116/2 |
| a0_seed1 − a0_seed2 | -0.0026 | [-0.0094, +0.0047] | [-0.0069, +0.0017] | 106/111/1 |

Per graph across 3 seeds: SD median 0.0105, p90 0.0307 | range median 0.0200, p90 0.0568
**Observed seed variation** (largest |mean Δ| among pairs) = 0.0038

Largest per-graph spread:

                                                                                                   family      sd   range
small_bert_bert_en_uncased_L-4_H-128_A-2_batch_size_64_test      small_bert_bert_en_uncased_L-4_H-128_A-2  0.1213  0.2400
small_bert_bert_en_uncased_L-6_H-768_A-12_batch_size_64_test    small_bert_bert_en_uncased_L-6_H-768_A-12  0.0763  0.1524
bert_en_cased_L-12_H-768_A-12_batch_size_64_test                            bert_en_cased_L-12_H-768_A-12  0.0676  0.1341
small_bert_bert_en_uncased_L-10_H-768_A-12_batch_size_64_test  small_bert_bert_en_uncased_L-10_H-768_A-12  0.0650  0.1257
small_bert_bert_en_uncased_L-6_H-128_A-2_batch_size_64_train     small_bert_bert_en_uncased_L-6_H-128_A-2  0.0594  0.1170
bert_multi_cased_L-12_H-768_A-12_batch_size_64_test                      bert_multi_cased_L-12_H-768_A-12  0.0596  0.1163
talking-heads_large_batch_size_16_train                                               talking-heads_large  0.0625  0.1151
talking-heads_large_batch_size_32_train                                               talking-heads_large  0.0593  0.1066
electra_base_batch_size_64_test                                                              electra_base  0.0534  0.1016
talking-heads_large_batch_size_16_test                                                talking-heads_large  0.0579  0.1006

## Main table

| ID | Variant | Mean τ | Paired Δ vs A0 | 95% family CI | Better / worse / tied | Last-epoch Δ | Params (total / effective) | Reading |
|---|---|---:|---:|---|---|---:|---|---|
| A0 | Full (seed 42) | 0.5383 | – | – | – | – | 795,999 / 795,998 | reference |
| A0′ | Full (seed 1) | 0.5395 | +0.0012 | [-0.0056, +0.0086] | 102 / 114 / 2 | +0.0027 | 795,999 / 795,998 | seed variation |
| A0″ | Full (seed 2) | 0.5421 | +0.0038 | [+0.0003, +0.0075] | 116 / 100 / 2 | +0.0035 | 795,999 / 795,998 | seed variation |
| A1 | No cross-config attention | 0.4902 | -0.0482 | [-0.0658, -0.0328] | 59 / 158 / 1 | -0.0480 | 795,999 / 664,924 | CI excludes 0 and |Δ| > seed variation: candidate clear effect |
| A2 | No SE attention | 0.5446 | +0.0063 | [+0.0003, +0.0126] | 121 / 96 / 1 | +0.0077 | 762,655 / 762,654 | CI excludes 0 and |Δ| > seed variation: candidate clear effect |
| A4 | Numeric encoding (configs + layout) | 0.5216 | -0.0168 | [-0.0231, -0.0109] | 57 / 160 / 1 | -0.0173 | 796,007 / 795,978 | CI excludes 0 and |Δ| > seed variation: candidate clear effect |
| A5 | No instance norm | 0.5331 | -0.0052 | [-0.0104, +0.0002] | 73 / 144 / 1 | -0.0056 | 794,975 / 794,974 | CI includes 0, |Δ| > seed variation: inconclusive |
| A6 | No padding fix | 0.5466 | +0.0082 | [+0.0031, +0.0136] | 136 / 80 / 2 | +0.0092 | 795,999 / 795,998 | CI excludes 0 and |Δ| > seed variation: candidate clear effect |

## Secondary statistics (graph bootstrap, family-level Wilcoxon) and run details

| Variant | median Δ | graph CI | Wilcoxon p (family means, secondary) | last-epoch family CI | best epoch per fold | GPU-h (training) | configs/step (mean over folds) |
|---|---:|---|---|---|---|---:|---:|
| a0_full | – | – | – | – | 48,48,50,48,46 | 0.84 | 64.0 |
| a0_seed1 | -0.0008 | [-0.0032, +0.0058] | 0.738 (n=42) | [-0.0044, +0.0104] | 46,42,40,48,50 | 0.82 | 64.0 |
| a0_seed2 | +0.0014 | [+0.0007, +0.0073] | 0.0845 (n=42) | [+0.0001, +0.0068] | 50,50,48,48,48 | 0.82 | 64.0 |
| a1_no_cross | -0.0166 | [-0.0604, -0.0371] | 1.15e-10 (n=42) | [-0.0661, -0.0321] | 50,50,50,44,50 | 0.82 | 64.0 |
| a2_no_se | +0.0024 | [+0.0022, +0.0108] | 0.122 (n=42) | [+0.0015, +0.0140] | 48,40,46,50,40 | 0.73 | 64.0 |
| a4_numeric | -0.0113 | [-0.0215, -0.0123] | 1.64e-06 (n=42) | [-0.0244, -0.0108] | 50,44,48,46,46 | 0.81 | 64.0 |
| a5_no_instnorm | -0.0055 | [-0.0086, -0.0017] | 0.00555 (n=42) | [-0.0115, +0.0003] | 50,48,50,46,50 | 0.74 | 64.0 |
| a6_no_padfix | +0.0047 | [+0.0047, +0.0119] | 0.00304 (n=42) | [+0.0026, +0.0157] | 44,48,46,46,38 | 0.82 | 64.0 |

## C-series: inference sensitivity (a0_full best checkpoints, no retraining)

Reference: the training-time final evaluation (EVAL_CHUNK 64, FINAL_TTA 10).

| Setting | mean τ | Δ vs reference | 95% family CI |
|---|---:|---:|---|
| chunk 128, TTA 10 | 0.5235 | -0.0148 | [-0.0174, -0.0123] |
| chunk 32, TTA 10 | 0.4825 | -0.0558 | [-0.0903, -0.0264] |
| chunk 64, TTA 1 | 0.5322 | -0.0062 | [-0.0068, -0.0055] |
| chunk 64, TTA 10 | 0.5383 | +0.0000 | [+0.0000, +0.0000] |

Notes: grouped 5-fold CV over train + valid (model families never split); absolute τ is not comparable with TGraph's folds. A1 zero-fills the cross-attention half (merge stays Linear(2H, H)); the earlier xla:default −0.138 used the old shrinking implementation. C-series rows are inference sensitivity, not component ablations.
