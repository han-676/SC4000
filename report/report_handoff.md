# Report handoff — layout and tile ranking

Updated 2026-11-09. The editable source is `report/report_sc4000_full.tex`.
The current compiled report is `report/final_report.pdf` (9 pages), built in
Overleaf and visually reviewed on 2026-11-09. Use this PDF for review/sharing.
`report_sc4000_full.pdf` and `reporta_with_tile.pdf` are older drafts. The
matching Overleaf project is packaged as `report/overleaf_report.zip`.

## Current report content

The source covers layout preprocessing, baseline and TGraph-based architectures,
main layout results, baseline LR/width/depth sweeps, component ablations with
paired family-bootstrap intervals, pruning, and a separate tile model and study.
Tile is no longer an unwritten placeholder.

- Layout main CV tau: nlp:random 0.911; nlp:default 0.558;
  xla:random 0.429; xla:default 0.394.
- Published baseline reference: 0.4734, five folds, 50 epochs; main NLP model:
  100 epochs. Their capacity and budgets differ.
- LR sweep reference is an independent execution (0.4731).
  LR 0.001 is retained under the predefined improvement rule.
- Width 512/depth 2 and width 256/depth 4 each qualify over the default.
  The latter is the cheaper tested follow-up candidate. Width 512/depth 4
  has not been tested.
- A-series final evaluation at seed 42: A0 0.5383; A1 0.4902; A2 0.5446;
  A4 0.5216; A5 0.5331; A6 0.5466. A3 was excluded.
  Paired intervals and the descriptive A0 three-seed analysis are included.
- Tile model-only ablation: 21 runs across full/T1--T5/minimal baseline,
  three seeds each. Means, kernel-bootstrap intervals, checkpoint selection
  and post-hoc epochs 82--100 deltas were checked against raw outputs.

## Tile training and inference

The full-model checkpoint arguments confirm ListMLE, 100 epochs, batches of
32 kernels, 64 configurations per kernel, hidden 128, three graph layers,
LR 0.001, weight decay 1e-5, warm-up 5%, gradient clip 1.0 and validation
every two epochs. Seeds 0/1/2 select epochs 38/42/62 by no-twin top-5.
Inference standardises scores within each kernel before averaging the seeds.
Validation twin lookup uses training kernels only (132/676 have a twin);
test lookup uses training plus validation kernels (284/844 have a twin).

Reconstructed validation: ensemble top-5 0.9838, with default 0.9912,
with default and train-twin lookup 0.9925. Tau 0.8432 is the ensemble's
full-ranking metric; lookup/fallback modify the selected list, not that tau.
These validation results do not identify the historical Kaggle upload.

## Submission provenance — final CSV identified

Historical team-reported scores: public 0.69644, private 0.71890.
The user identified `/Users/ngvanthang/Downloads/submission_final.csv` as the
final result. Its exact bytes are archived as `out/submission_final.csv`.
SHA-256: `bcef963b5c441da8ae8aaccc477baa26092210c8fbf9a3813a64aa39599618c5`.
It contains 894 unique IDs: 844 tile and 50 layout. The final CSV matches the
reconstruction below byte for byte. The association with the reported Kaggle
scores is supplied by the user; no Kaggle API/history verification was performed.

- `out/submission.csv`: all 844 tile rows are the sample placeholder
  `0;1;2;3;4`; it does not contain the learned tile rankings.
- Both `out/layout/submission_all_layout*.csv` likewise retain tile placeholders.
- `out/tile/submission_with_tile.csv` matches all 844 saved tile predictions.
  It has 894 total rows, but its layout values must not be assumed to identify
  the final layout submission.
- `report/analysis/tile/submission_candidate_with_saved_tile.csv` is a new,
  explicitly unscored candidate. It preserves the 50 layout rows in
  `out/submission.csv` and replaces only the 844 tile rows with saved predictions.
  The originals were preserved. This reconstruction is byte-identical to the
  user-identified final CSV; it is not a new submission or a new scored run.

The CPU recomputation matches 723/844 saved test rankings exactly and 732/844
as unordered sets with lookup/default enabled. The mismatch is not resolved.
No device, preprocessing or tie-breaking explanation has been established.

## Remaining actions

1. Deferred at the user's request: exact tile inference reproduction. Retain
   the report's limitation; no TC1 setup or new inference job is required now.
   If resumed, the tile runner can use `report/scripts/check_tile_reproduction.py` in the original
   data/environment to capture device, code/checkpoint/data hashes, per-kernel
   comparisons and scores. See `report/analysis/tile/README.md`.
2. Recompile and visually review again if the source changes. The current
   9-page PDF was checked for table/figure clipping, references and contributions;
   Tables 7 and 9 are dense but readable.

## Confirmed contributions

All roles are now confirmed. A-series IDs below refer to layout experiments,
not the separately labelled tile T-series.

- Phan The Manh: TGraph re-implementation, data pipeline, training/cluster jobs,
  NLP layout models, baseline and report.
- Pham Gia Phuc: tile design/training/inference, tile ablation study/analysis,
  layout A5 (no instance normalisation), A6 (no padding fix), tile report section.
- Nguyen Van Thang: baseline width/depth study, layout A1 (no cross-configuration
  attention), A2 (no SE channel attention), report.
- Chu Gia Han: baseline learning-rate study, A0 full-model layout reference.
- Luu Nguyen Ngoc Anh: layout A4 (numeric encoding instead of categorical
  embeddings), report and presentation slides.

## Reproducible evidence

- `report/analysis/ablation/`: pinned source, raw-result provenance,
  bootstrap summaries and per-graph deltas.
- `report/analysis/baseline/`: original published sweep CSVs and reference identities.
- `report/analysis/tile/`: verified seed summaries, paired intervals,
  checkpoint arguments and submission-file hashes.
- `report/scripts/make_ablation_figure.py`: builds the layout effect figure.
- `report/scripts/check_tile_evidence.py`: audits all tile runs and intervals.
- `report/scripts/audit_tile_submission.py`: audits metadata and builds the
  separate submission candidate without overwriting any original.
