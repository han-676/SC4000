# Data findings 

Produced by `uv run python scripts/run_eda.py` over every graph; raw tables are written to
`outputs/eda/` (`graphs.csv` contains one row per graph).

## Size and shape

| collection | train / valid / test graphs | nodes (median, max) | configs per train graph (median, max) | configurable nodes (median) |
|---|---|---|---|---|
| tile:xla | 5709 / 676 / 844 | 35, 394 | 842, 19,991 | — (one 24-dim config per kernel) |
| layout:xla:random | 69 / 7 / 8 | 10k, 44k | 8.4k, 100k | 382 |
| layout:xla:default | 61 / 7 / 8 | 10k, 44k | 10.5k, 100k | 381 |
| layout:nlp:random | 207 / 20 / 17 | 3.3k, 22k | 67k, 100k | 200 |
| layout:nlp:default | 198 / 20 / 17 | 3.3k, 22k | 68k, 100k | 216 |

- Test layout graphs have exactly 1,000 configs to rank. Train graphs have up to 100k.
- One NLP graph's `node_config_feat` is 1.3 GB uncompressed (90k configs × 200 nodes × 18). **You can't load all configs at once:** sample ~1,000 per graph per epoch (`sc4000.data.iter_rows` streams them).
- Layout xla has very few graphs: 69/61 train and only 7 valid. Its validation score will be noisy (one graph = 14% of the score).

## Target / runtime
- Runtime spread inside a graph (max/min, train median): tile **38×**, layout xla random 2.3×, default 1.8×, nlp random 1.5×, default 1.2×.
  The `default` searches are concentrated near good configs, so the differences are small and ranking them is harder.
- **Measurement noise is tiny.** Exact duplicate configs (same features) differ in runtime by ~0.0–0.1% (median),
  ≤1% worst case for layout. Treat the target as essentially deterministic.
- **Many duplicate configs**: 44% of layout:xla:default train configs and 14% of nlp:default are exact duplicates
  (random search: ≤0.1% for nlp, 30% for xla). De-duplicate (average runtime) before training a ranking loss, otherwise
  pairs of identical configs with tiny runtime differences add noise to a pairwise/listwise loss.

## Features
- `node_feat` columns that never vary in train: 39 (tile), 28 (layout xla), **100 of 140** (layout nlp).
  Drop them (lists in `outputs/eda/leakage_and_notes.txt`). Remaining features have heavy-tailed scales (shapes, sizes): use log1p + standardisation.
- No opcode appears in test that is absent from train, in any collection.

## Splits and leakage
- random and default layout collections share the same graphs (same model searched two ways), always within the same split
  (0 graphs are train in one search and test in the other). Safe, and you can train one model on both searches with a "search type" flag.
- **Tile kernels repeat across splits.** **279/844 tile test** kernels and 132/676 valid kernels are byte-identical
  (opcodes, edges, node features) to a train kernel, often from a different model name (e.g. many `efficientnet_b7` kernels).
  - Looking up the twin's measured runtimes for the same config gives a top-5 score of **0.999 on those 132 valid kernels**
    (configs match 100%).
  - Consequence 1 (validation): a model's tile valid score is inflated by these memorisable kernels. **Report tile valid
    on "all" and on "no train twin" kernels separately**.
  - Consequence 2 (method): a legitimate trick for the final submission is lookup for twinned kernels + model for the rest.
    It only uses the provided training data, but describe it explicitly in the report so it reads as a design choice, not a hidden leak.
    It's also a clean ablation: model vs model+lookup.
- Layout: only 1–3 valid/test graphs per collection have a train twin, so this doesn't matter much there.

## Proposed validation 
Train on `train`, evaluate on the official `valid` with `metrics.py`, average the 5 collection scores as Kaggle does.
Report the tile score with and without the twin kernels. Final model may be retrained on train+valid.
