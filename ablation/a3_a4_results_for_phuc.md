# Tile ablations a3 & a4 — results

**Owner:** manh003 · **Date:** 2026-11-07 · **Cluster:** CCDS-TC1 (UGGPU-TC1, Tesla V100-32GB)
**Env:** torch 2.14.1+cu126 · **Collection:** tile:xla
**Data fingerprint (matches ABLATIONS.md):** `node_keep=101/7715.0000 node_mean=101/37.7642 cfg_keep=21/230.0000 cfg_mean=21/25.2865 train=5709 valid=676 test=844`

## Variants

| Variant | Flag | Change vs full model |
|---|---|---|
| `a3_mse_loss` | `--loss mse` | Trained to **predict runtime (MSE)** instead of to **rank (ListMLE)**. |
| `a4_no_node_features` | `--no-node-feat` | Each node uses **only its opcode embedding**, dropping the 140 per-node features. |

## Method

- 3 seeds (0, 1, 2) per variant, everything else at `tile_train.py` defaults (100 epochs, hidden 128, 3 GraphSAGE layers, lr 1e-3, early join, directed).
- Metrics on the **validation split** (676 kernels). `top5` = top-5 config score; `tau` = Kendall τ rank correlation; `*_notwin` = restricted to the 544 kernels without train-twin duplicates (harder, cleaner subset).
- Checkpoint selected by best `top5_notwin` (default `--select top5`). "Best epoch" = that checkpoint; "Last epoch" = epoch 100.

## Results — averaged over seeds (mean ± std, n=3)

### Best-epoch checkpoint (the delivered model)

| Variant | top5 | top5 (no-twin) | τ | τ (no-twin) |
|---|---|---|---|---|
| a3_mse_loss | **0.9779 ± 0.0023** | 0.9748 ± 0.0030 | **0.8239 ± 0.0018** | 0.8164 ± 0.0006 |
| a4_no_node_features | **0.9730 ± 0.0021** | 0.9698 ± 0.0019 | **0.7793 ± 0.0055** | 0.7714 ± 0.0047 |

### Last epoch (epoch 100)

| Variant | top5 | top5 (no-twin) | τ | τ (no-twin) |
|---|---|---|---|---|
| a3_mse_loss | 0.9755 ± 0.0039 | 0.9717 ± 0.0045 | 0.8276 ± 0.0006 | 0.8187 ± 0.0013 |
| a4_no_node_features | 0.9639 ± 0.0007 | 0.9568 ± 0.0010 | 0.7989 ± 0.0025 | 0.7825 ± 0.0024 |

## Per-seed detail

### a3_mse_loss

| Seed | Best epoch | top5 (best) | τ (best) | top5 (ep100) | τ (ep100) |
|---|---|---|---|---|---|
| 0 | 76 | 0.9790 | 0.8226 | 0.9767 | 0.8280 |
| 1 | 84 | 0.9752 | 0.8260 | 0.9711 | 0.8269 |
| 2 | 72 | 0.9795 | 0.8231 | 0.9786 | 0.8279 |

### a4_no_node_features

| Seed | Best epoch | top5 (best) | τ (best) | top5 (ep100) | τ (ep100) |
|---|---|---|---|---|---|
| 0 | 22 | 0.9753 | 0.7820 | 0.9639 | 0.7998 |
| 1 | 14 | 0.9728 | 0.7730 | 0.9632 | 0.8009 |
| 2 | 30 | 0.9710 | 0.7828 | 0.9647 | 0.7961 |

## Notes

- **a4 peaks early on top5 but keeps gaining τ.** Without node features the best `top5` checkpoint lands at epoch 14–30, yet τ is still rising and is noticeably higher at epoch 100 (0.799 vs 0.779 best). The top5-based checkpoint picks a slightly earlier, lower-τ model. Flag if you'd prefer τ-selected checkpoints (`--select tau`) for the write-up.
- **a3 is stable and strong**, best epoch ≈ 72–84, best and last epoch close together.
- Both variants train tightly across seeds (std ≤ ~0.005).
- **Comparison to the full model (ListMLE) is NOT included here** — `out/tile/` (the baseline) is not on this account, so `ablation/summary.py` (per-kernel diff vs full model + 95% bootstrap CI) has not been run. Please run it against your baseline, or share `out/tile/` and I'll run it.

## Files on cluster (`~/SC4000-tile/out/tile_ablations/`)

```
a3_mse_loss/{done_seed0,1,2.json, history_seed0,1,2.csv, valid_seed0,1,2.csv, model_seed0,1,2.pt, state_seed0,1,2.pt}
a4_no_node_features/{same layout}
```
Per-seed JSON (`done_seed*.json`) holds the best-epoch metrics; per-epoch curves are in `history_seed*.csv`.
