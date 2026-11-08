# Layout A-series — frozen-v2 results on main

This directory contains the **layout:nlp:default** ablation workflow. Tile's
separate T-series scripts are in [../tile_ablation/](../tile_ablation/).
Use `main` for the current report, code and returned results.

## Current evidence

- Eight completed result ZIPs in [results/](results/): A0 at seeds 42/1/2,
  plus A1 (no cross-attention), A2 (no SE attention), A4 (numeric encoding),
  A5 (no instance normalisation) and A6 (no padding fix), at seed 42.
- A3 edge removal was excluded. Message passing is always enabled.
- Five grouped folds, 218 held-out graphs, 42 families, 50 epochs.
- Best-checkpoint final evaluation: up to 3,000 configurations, ten shuffles.
- The reviewed bootstrap/seed analysis is in
  [../report/analysis/ablation/](../report/analysis/ablation/).
- `results/c_series/` records separate inference sensitivity, including the
  independently reproduced fold-3/chunk-32 outlier. It is not a component-by-TTA study.

The immutable official package is `frozen_v2.zip`, SHA-256
`fa91d6d9a56427b54b60e5b85a0f7cf75457814c60bc9b38bd9b69216ef43931`.
Its source hash is
`b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3`.
The source, manifests, environment files, runtime wrappers and result ZIPs in
this directory retain their original bytes. Do not alter a frozen result or
repackage an original ZIP.

## Reproduce analysis

From the repository root, with NumPy, pandas and SciPy installed:

```bash
python ablation/ablation_table.py ablation/results/result_a*.zip --out /tmp/layout_ablation_audit
python ablation/tests/test_scope.py
bash ablation/tests/test_wrappers.sh
```

The analyzer validates packaged file manifests and experiment hashes before
comparing paired held-out graphs. Its 10,000-sample family bootstrap is
conditional on the fitted CV models; seed variation is described separately.

## Training environment and historical protocol

Training is complete; no new run is required for the reviewed report. To
reproduce the original training, extract `frozen_v2.zip` into a fresh directory
and follow its self-contained README and release checks. It uses
`env_lock.txt` and verifies the historical Python 3.11.14 / Torch 2.14.1+cu126
environment. Do not substitute the root tile environment.

[SOURCE_COMPARISON.md](SOURCE_COMPARISON.md) explains how A0 relates to the
historical 100-epoch nlp:default model in the LFS handoff archive under
`outputs/`; A0 is its own rerun reference, not the historical 0.558 score.
The [amended execution plan](TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md),
[progress record](PROGRESS.md) and [A3 migration notes](A3_REMOVAL.md) preserve
the original protocol and release provenance. They are historical records,
not competing current report summaries.

Frozen v1 is retained **only** because `tests/test_scope.py` compares model ASTs
against it; do not train from it. Superseded skeletons, phase-one patches and
old release logs are available in the original `ablation` branch history.
