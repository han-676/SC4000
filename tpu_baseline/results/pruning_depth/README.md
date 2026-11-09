# Pruning-depth study — raw evidence (Table 8)

Owner: **manh003**. Collection: `layout:nlp:default`. Baseline model, five folds, 50 epochs per hop.
This is the evidence behind **Table 8** of the report (pruning depth 1–5 hops) and the
"≈2,850 vs ≈20,000 nodes" row of Table 3. Model checkpoints (`.pt`) are omitted; everything that
documents *what was run and the result* is here.

## How it was run
`prune_sweep.sh` is the SLURM job script. It runs the baseline at `PRUNE_HOPS = 1,2,3,4,5`
(five folds each), writing one `out_pr_hops<H>/` directory per hop. The per-hop `run_settings.json`
records `"PRUNE_HOPS": <H>` (proof each hop was actually run), and the job stdout is in
`logs/prune_72703.out` and `logs/prune_72740.out` (the sweep resumed across two jobs).

## Files (per hop H = 1..5, in `out_pr_hopsH/`)
- `run_settings.json` — full config, incl. `PRUNE_HOPS`, `EPOCHS=50`, `K_FOLDS=5`.
- `done_fold{0..4}.json` — final result per fold.
- `history_fold{0..4}.csv` — per-epoch curve (`epoch, loss, val tau, ...`, with `s/epoch` and GPU GB).

The job logs (`logs/prune_*.out`) print, per hop, the line
`CV mean over all 218 held-out graphs: +0.4xxx`, the `N s/epoch | Y GB` per epoch, and the
`largest graph (N nodes)` at load time.

## Table 8 values and where each comes from
| Hops | τ (CV mean) | s/epoch | Peak GPU | Largest graph | Source |
|---|---|---|---|---|---|
| 1 | 0.4727 | 5  | 2.1 GB  | 2,850  | logs `CV mean` / `s/epoch`\|`GB` / `largest graph` |
| 2 | 0.4673 | 8  | 3.8 GB  | 5,104  | same |
| 3 | 0.4619 | 14 | 7.0 GB  | 9,456  | same |
| 4 | 0.4552 | 21 | 11.2 GB | 15,127 | same |
| 5 | 0.4674 | 27 | 14.6 GB | 19,668 | same |

τ is the mean over all 218 held-out graphs in the five folds' `done_fold*.json` (`per_graph`).
Hops-1 (0.4727) is a separate execution of the reference configuration; the report's baseline
reference is 0.4734 (width/depth study) and the LR study's is 0.4731. All three round to 0.473.

**Verification (2026-11-09).** Every Table 8 value can be recomputed from the committed files
without the job logs: τ from `per_graph`, s/epoch as the mean of `sec_epoch` in
`history_fold*.csv` (4.6, 8.1, 14.0, 21.4, 27.5), peak GPU as the max of `peak_gpu_gb`
(2.1, 3.8, 7.0, 11.2, 14.6) and largest graph as `nodes_max` in `done_fold*.json`
(2,850, 5,104, 9,456, 15,127, 19,668). The `logs/prune_*.out` files cited above are not
committed.
