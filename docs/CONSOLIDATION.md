# Consolidation onto main — 2026-11-09

`main` is the canonical checkout for the report, final submission and experiment
evidence. Contents were consolidated from these reviewed source revisions:

| Source | Revision | Material |
|---|---|---|
| main | a4b7536 | Existing structured utilities, notebooks, historical experiment records and LFS source handoff |
| tile | 9b4bd34 | Reviewed 9-page PDF/source/Overleaf ZIP, report analyses, final CSV, tile code/results |
| ablation | be81f61 | Frozen layout source/manifests/environment, all eight results and C-series evidence |
| baseline | 2d5b807 | Baseline implementation, scripts, LR results and combined width/depth results |

This is a content consolidation, not a force push or a history rewrite. The
original working branches and their commits remain available for provenance.
No data, training, prediction submission or new experimental result was created
by this consolidation.

## Canonical paths and collision resolution

- `report/final_report.pdf` is the reviewed compiled report;
  `report/report_sc4000_full.tex` is its source and `report/overleaf_report.zip`
  is the upload project. The source and PDF are unchanged from the reviewed revision.
- `out/submission_final.csv` is the exact user-identified final CSV. All 844
  tile and 50 layout rows match the saved components; its original checksum is
  preserved in `report/analysis/tile/submission_provenance.json`.
- `ablation/` is reserved for the frozen **layout A-series**.
- Tile scripts formerly under the tile branch's `ablation/` are now
  `tile_ablation/`; job self-resubmission, setup, guide and summary paths were
  updated. This prevents the two incompatible `setup_env.sh` files from
  overwriting each other. Tile model/training code remains at the repo root.
- T3/T4 best model files were moved from the tile branch's duplicated
  checkpoint folder into `out/tile_ablations/<variant>/`, matching the other
  variants. All seven tile configurations retain best checkpoints for three
  seeds. Resume states are omitted.
- `src/sc4000/`, `scripts/`, `notebooks/` and `experiments/` preserve earlier
  structured work. The root environment is the tile environment; frozen layout
  and baseline jobs retain their separate setup/lock instructions.

## Outdated material removed from the current tree

- Two superseded report PDFs, the obsolete correction checklist, the old
  ablation image, and unused preliminary report fragments/bibliography.
- The outdated root handoff containing A3, in favor of the amended plan under
  `ablation/` and the current `report/report_handoff.md`.
- Early skeleton/phase-one deliveries, P2/P3 patches and superseded release
  logs. Current frozen-v2 evidence remains. Frozen v1 is retained because the
  existing structural regression test requires it.
- The baseline width-only ZIP, rounded CSV and duplicate handoff. Their
  contents are contained in the unchanged combined width/depth archive.
- Duplicate T3/T4 raw-output folders, per-seed resume states and obsolete
  upload/planned-configuration notes. Raw tile outputs and best checkpoints
  are retained in the canonical `out/` locations.

Removed material remains recoverable from the source revisions above. The
original frozen/result archives, locked source/manifests, baseline runtime code,
historical handoff archive and final submission bytes are preserved.

## Validation performed

- Seven existing structured-data/metric unit tests passed.
- Layout scope/model equivalence and all wrapper failure-propagation checks
  passed without GPU use or submitting jobs.
- All ten retained result-archive SHA-256 checks passed. Frozen source,
  manifests, runtime scripts and the reviewed PDF/LaTeX/final CSV retain their
  original bytes; the baseline combined archive remains an LFS object.
- All 21 tile runs and published paired intervals were rechecked; all 21 best
  checkpoints are present under the canonical output paths, without resume states.
- The complete layout analyzer reran against the consolidated eight archives;
  its summary CSV is byte-identical to the reviewed analysis.
- Migrated shell/Python syntax, canonical documentation links and cleaned
  Overleaf archive contents passed checks. The saved aligned CPU log retains
  its original trailing spaces; other staged text passes whitespace checks.

## Deferred limitation

Exact tile inference reproduction is deferred by the user. The report records
the 723/844 exact CPU matches; its diagnostic remains available but no new job
is authorized or required by this consolidation. The final combined CSV and
the report's model-only validation/bootstrap numbers have been verified.
