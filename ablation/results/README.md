# Person 2 results: frozen v2

Both original result ZIPs are committed as regular Git files. Clone or pull the `ablation` branch; Git LFS is not required for these two archives.

```bash
cd ablation/results
sha256sum -c SHA256SUMS
```

On macOS use `shasum -a 256 -c SHA256SUMS`.

| Archive | Variant | Completion |
|---|---|---|
| `result_a1_no_cross.zip` | A1, cross-attention disabled | 5 folds, 218 unique held-out graphs |
| `result_a2_no_se.zip` | A2, SE disabled | 5 folds, 218 unique held-out graphs |

Source hash: `b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3` (frozen v2). Account: `vanthang001`.

Local validation on 2026-11-05 passed: archive checksums, ZIP integrity, every internal manifest entry (size and SHA-256), packaged source and manifest identities, intended preset differences, all five done-fold records, 218 non-overlapping held-out graphs, and matching best/last-epoch graph sets. Source bytes match the frozen-v2 implementation. A1's checksum also matches the cluster packaging output supplied by P2; the separate cluster checksum confirmation for A2 has not been recorded.

Person 1: verify these checksums after pulling, then include these archives with the matching frozen-v2 A0/P3 results in the common analysis. Receipt/acceptance by Person 1 and the comparative analysis are still pending. Preserve these ZIPs without repackaging, and retain cluster checkpoints/resume states until the team confirms completion. No ablation effect is inferred here.

# Person 1 results: frozen v2

| Archive | Variant | Completion |
|---|---|---|
| `result_a0_full.zip` | A0, seed 42, includes the C-series rescore JSONs | 5 folds, 218 held-out graphs |
| `result_a0_seed1.zip` | A0, seed 1 | 5 folds, 218 held-out graphs |
| `result_a0_seed2.zip` | A0, seed 2 | 5 folds, 218 held-out graphs |

Source hash: `b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3` (frozen v2). Account: `giahan001`.

Validation on 2026-11-07 passed: every internal manifest entry (SHA-256), five done-fold records per variant, and the `ablation_table.py` pre-checks across all eight archives.

## C-series rescoring of `a0_full` (best checkpoints, no retraining)

| Setting | Job | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean τ (218 graphs) | Δ vs control | 95% family CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| chunk 64, TTA 10 (control) | 72755 | 0.5344 | 0.5390 | 0.5536 | 0.5384 | 0.5264 | 0.5383 | n/a | n/a |
| chunk 64, TTA 1 | 72750 | 0.5273 | 0.5332 | 0.5481 | 0.5336 | 0.5189 | 0.5322 | -0.0062 | [-0.0068, -0.0055] |
| chunk 128, TTA 10 | 72754 | 0.5179 | 0.5210 | 0.5402 | 0.5236 | 0.5152 | 0.5235 | -0.0148 | [-0.0174, -0.0123] |
| chunk 32, TTA 10 | 72753 | 0.5327 | 0.5296 | 0.5491 | **0.2910** | 0.5183 | 0.4825 | -0.0558 | [-0.0903, -0.0264] |

The control reproduces the training-time finals (largest per-graph difference 4.4e-7).

**Fold 3 at chunk 32 is an outlier and it reproduces.** All 45 fold 3 graphs score lower than the control (by 0.024 to 0.513); the other four folds average -0.0059. Job 72761 reran fold 3 at chunk 32 on a different node (TC1N06, 72753 ran on TC1N04), using a byte-identical source and checkpoint in an isolated directory: τ 0.2910 again, all 45 graphs within 2.5e-7, GPU uncorrected ECC count 0. This rules out a one-off job fault. The mechanism is not established, and whether other seeds behave the same way has not been tested, so the -0.0558 should be reported with this fold breakdown and not read as a typical chunk 32 effect. No results were dropped or replaced.

Logs and the recheck record are in `c_series/`. `result_a0_full.zip` is not modified by the recheck.
