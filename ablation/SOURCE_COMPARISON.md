# Source comparison: historical nlp:default vs the ablation source

This is the retained skeleton-v0.2 provenance audit (source hash recorded below). The current A3-removal candidate and its validation/release status are documented in `A3_REMOVAL.md` and `PROGRESS.md`; the audit below does not claim GPU validation of that candidate.

Required by handoff v3.2 (updated on `main`, changes #34–#35; section 5 "Historical reference archive", phase 0).

## Inputs, verified
| Item | Value | Check |
|---|---|---|
| Archive | `outputs/teammate_handoff_20261024.tar.gz` (Git LFS) | sha256 `355f3618798c39e22ba52ad295e7f90ab521ff10fb4e3e53148a71c83c12a9ad` = handoff |
| Archive contents | 138 files | all match the archive's own `sha256_manifest.json` |
| Historical source | `layout_nlp_default/tpu_nlp.py` | sha256 `1707c7c4b3926f1689de4d6145ca8b9ca8dbc07ba8aac250aaf22ee054f6b1fe` = handoff |
| Historical result | 5 `done_fold*.json`, 218 held-out graphs | mean graph-level τ 0.557888 = handoff |

`git-lfs` is not installed on TC1; the object was fetched through GitHub's LFS batch API (SSH-authenticated) and
verified by its sha256.

## Result
The ablation source (`source_hash` `7ba0feb24aa0f34cfcd64d47ab9bac2a6143861f0a9ca4ffb882fafa5e72099b`) keeps the
historical model, data pipeline, loss, optimiser and training loop. Compared function by function (AST source
segments), these are **byte-identical** to the historical file:

> `GraphBatch, InstanceNorm, Normalizer` (incl. `nodes`, `layout_codes`, `config_codes`, `state`), `_check_cfg,
> apply_prune, cfg, cfg_tensor, check_arrays, ci95, dedup, evaluate, family, forward` (both models), `iter_rows,
> kendall, load_model, load_test, make_epoch, make_optimizer` (incl. the LR lambda), `npz_header, pair_loss,
> prune_graph, read_cfg_int8, read_cfg_rows, save_atomic, sum_adjacency, sym_adjacency, train_step`, `Sizer.k`.

**Folds:** the historical `done_fold*.json` hold out exactly the same 218 graphs, with the same fold for **218/218**
graphs as `fold_manifest.csv`.

## Every difference, with its reason
| Where | Historical | Ablation source | Classification |
|---|---|---|---|
| `EPOCHS` | 100 | 50 | planned: frozen A0 default (handoff section 4) |
| seeds | one `SEED = 42` | `DATA_SEED = 42`, `TRAIN_SEED = 42` | planned (7.1 item 1); both 42, so the config cap sample, folds, model init and epoch sampling use the same seeds as before |
| `GMem`, `make_folds` | `SEED` | `DATA_SEED` | planned (seed split), same value |
| `set_seed` default | `SEED` | `TRAIN_SEED` | planned (seed split), same value |
| `score_configs` | shuffle p = `default_rng(0 + p)` for every graph | `default_rng((DATA_SEED, sha256_id(graph), p))` | planned (7.1 item 1d); changes which configs share an evaluation chunk, so in-training validation τ, and hence best-epoch choice, can differ from the historical run |
| `Block.__init__` | `merge = Linear(2H if CROSS_ATTN else H, H)` | `Linear(2H, H)` always | planned (7.1 item 11a); A0 has `CROSS_ATTN=True`, so identical in A0 |
| `Block` / `TGraphModel` | – | P2 / P3 region marker comments | planned (7.1 item 11) |
| `stage_train` | test prediction after the 5th fold (`maybe_predict`) | fold status only | planned deviation (README) |
| `stage_train` | final eval of the best checkpoint | + last-epoch eval, manifest row asserts, job records, identity check | planned (7.1 items 1c, 6, 7) |
| `stage_check` | quick check | + hashes, parameter accounting, structural gradient check | planned (7.1 item 9) |
| `find_root`, `load_graphs` | raise if no data / count every graph | return `None` (identity/prepare need no data) / skip unloaded configs | infrastructure only |
| new stages | – | `manifest`, `identity`, `prepare`, `rescore`, `a0dump` | planned (7.1 items 1c, 6, 8; 7.3) |
| `Sizer.summary` | – | records configs per step | planned (7.1 item 6) |
| a check-stage print | "folds must run sequentially…" | "(plus ~10 min data loading per job)" | cosmetic |

**Corrected during this comparison:** skeletons v0 / v0.1 had changed the `Sizer.k` floor to `max(min(2, c), …)`.
The historical line is `max(1, …)`, and it is restored exactly in v0.2. The change had no effect on this data: every
graph's pool is 10,000 configs after dedup and cap, and the largest pruned graph has 2,850 nodes, so both versions
give 64 configs per step for all 218 graphs on a V100.

## Environment
The ablation now locks the historical `environment_freeze.txt` (36 packages: torch 2.14.1+cu126, numpy 2.2.6,
pandas 2.3.3, scipy 1.15.3). The Python version is not recorded in the archive; we use 3.11.14 (module
`python/3.11`). Skeletons v0 / v0.1 had pinned torch 2.5.1+cu121, numpy 2.4.6, pandas 3.1.0 and scipy 1.17.1.

## What this does and does not establish
- A0 is still **rerun** from the frozen source and is the only reference for A1–A6. The historical checkpoints and
  0.557888 are audit evidence only (handoff section 5).
- Differences from the historical run are limited to the planned protocol changes above. Of these, the 50-epoch
  schedule and the per-graph scoring shuffles can change A0's τ, so A0 vs 0.557888 is **not** a controlled
  comparison.
