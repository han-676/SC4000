# Tile ablations a3 & a4 — raw outputs

Owner: manh003 · Collection: tile:xla · 3 seeds (0,1,2) per variant · 100 epochs, best-top5 checkpoint.
Training logs (`.out`/`.err`) and model checkpoints (`.pt`) are intentionally **not** included — these are the raw result/metric files only.

## Variants
- `a3_mse_loss/` — flag `--loss mse` (train on MSE regression instead of ListMLE ranking).
- `a4_no_node_features/` — flag `--no-node-feat` (nodes use only the opcode embedding, not the 140 node features).
Everything else is at `tile_train.py` defaults.

## Files (per variant, seed = 0,1,2)

**`done_seed{N}.json`** — final result at the best epoch:
```
seed, best_epoch, valid: { top5, top5_notwin, tau, tau_notwin }
```

**`history_seed{N}.csv`** — per-epoch training curve (evaluated every 2 epochs):
```
epoch, loss, top5, top5_notwin, tau, tau_notwin, top5_with_default
```

**`valid_seed{N}.csv`** — per-kernel validation at the best checkpoint (676 kernels):
```
graph, has_twin, top5, tau
```

## Metric notes
- `top5` — tile top-5 slowdown score, `2 − (best runtime among the top-5 predicted)/(true best)`; 1.0 = the true best config is in the predicted top 5.
- `tau` — Kendall's τ rank correlation between predicted and true order.
- `*_notwin` — restricted to kernels with no train-twin duplicate (harder subset).
- `top5_with_default` — top-5 score when the compiler's default config is also available to pick.
- `has_twin` (in valid_*.csv) — whether the kernel has a train-twin duplicate.

## Final results (from the done_*.json), mean ± std over seeds
| Variant | top5 | τ |
|---|---|---|
| a3_mse_loss | 0.9779 ± 0.0023 | 0.8239 ± 0.0018 |
| a4_no_node_features | 0.9730 ± 0.0021 | 0.7793 ± 0.0055 |
