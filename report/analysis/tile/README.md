# Tile evidence audit

The report's tile section now distinguishes descriptive validation effects,
checkpoint selection, and the post-hoc later-epoch analysis. It does not use
0.005 as a statistical noise threshold or claim equivalence between variants.

## Available evidence

The update to `tile` commit `2dca52b` supplies all results under `out/tile/`
and `out/tile_ablations/`: full model, T1--T5 and minimal baseline, each with
seeds 0, 1 and 2, per-kernel chosen-checkpoint scores, per-seed summaries and
training histories. The earlier T3/T4 copies are no longer the only evidence.

With NumPy installed, run `python3 report/scripts/check_tile_evidence.py` to
reproduce `available_evidence.json` and `paired_summary.csv`. This checks all
21 runs: 676 distinct validation kernels per
seed, 544 without train twins, matching graph sets across seeds, agreement
between per-kernel scores and the chosen-checkpoint summary, selection by
maximum no-twin top-5, and the ten evaluation epochs 82, 84, ..., 100.
It summarizes sample standard deviation across the three training seeds,
recomputes all selected-checkpoint bootstrap intervals, verifies them against
`out/tile_ablations/summary.csv`, and derives the late-window deltas from the
histories. It also records the sample SD and range of paired per-seed effects.

## Bootstrap method and interpretation limits

The bootstrap matches the tile branch's `ablation/summary.py` (now
`tile_ablation/summary.py` on main): first average each kernel's scores
over the three seeds, then compute variant-minus-full paired differences.
Draw 10,000 kernel samples with replacement, using NumPy `default_rng(0)` with
one RNG stream across T1--T5/baseline and metrics in this order: top5,
top5_notwin, tau, tau_notwin. The interval is the 2.5th--97.5th percentile of
the mean paired difference. Kernels are sorted by graph name; no-twin analyses
retain the 544 kernels without an identical training kernel.

These conditional intervals assume independent kernels and do not cover
training-seed uncertainty, checkpoint/heuristic selection, dependence between
related kernels, or multiple comparisons. No-twin results are a sensitivity
check, not a correction for every possible source of dependence. The old
summary.md's statement that differences below 0.005 are noise is not adopted.

Full-model top5 is 0.9816 ± 0.0019 and tau is 0.8317 ± 0.0078 (sample SD across
three seeds). T5's paired seed-delta SD in tau is 0.0287: a kernel-only interval
does not describe this variability. T3's top5 upper bound is slightly above
zero, despite rounding to +0.0000. The report states both facts explicitly.

The original checkpoint criterion is maximum no-twin top5. The epochs 82--100
window (ten evaluation points) was examined post-hoc; its mean deltas are
exploratory and do not provide independent confirmation. Per-epoch per-kernel
scores would be needed for a paired later-window bootstrap; the aggregate
histories alone do not supply them. No later-window intervals are invented.

The model-only table and late-window deltas have been checked against raw
results. The ensemble/lookup/fallback aggregate scores remain from the
teammate's report; they are separate from this model-only bootstrap audit.
No training code, model settings or checkpoints were changed or executed.

## Training arguments and final submission

`checkpoint_metadata.json` records the saved full-model arguments, hparams,
selected epochs and hashes. `audit_tile_submission.py` reads only checkpoint
metadata using a restricted pickle reader; tensor storages are not executed or
loaded as model weights. Saved seeds 0/1/2 use ListMLE, 100 epochs, 32 kernels
and 64 configs per step, LR 0.001, weight decay 1e-5, warm-up 5%, clip 1.0 and
validation every two epochs. They select epochs 38/42/62 by no-twin top5.
The saved metadata is distinct from defaults inferred from current code.

The user identified `~/Downloads/submission_final.csv` as the final result.
Its exact bytes are archived as `out/submission_final.csv`, SHA-256
`bcef963b5c441da8ae8aaccc477baa26092210c8fbf9a3813a64aa39599618c5`.
The file contains all 844 saved tile predictions plus all 50 layout rows from
`out/submission.csv`. `submission_candidate_with_saved_tile.csv` independently
reconstructs it byte for byte. `submission_provenance.json` records file hashes,
placeholder counts and the user-supplied score association. No Kaggle API
query or new submission was made.

`out/submission.csv` and both layout submission CSVs have placeholders in all
844 tile rows. `out/tile/submission_with_tile.csv` contains the learned tile
rows but none of its 50 layout rows match the identified final CSV. Thus neither
intermediate file alone should be labelled as the final combined submission.

Reproduce the metadata/submission audit with NumPy installed:

```bash
python report/scripts/audit_tile_submission.py
```

## Exact inference reproduction — resolved as run-to-run variation (2026-11-09)

GPU rerun (`out/tile/predict_recomputed_cuda.txt`, `recompute_predictions.py`, V100,
torch 2.14.1+cu126) with lookup and fallback enabled: 724/844 exact, 735/844 same set.
A second pass on the same GPU changes 122/844 rows from the first pass. All 120 rows
that differ from the saved file are kernels without a twin (twin rankings come from
measured runtimes). Of those 120, the first differing slot is 1 in 38 rows, 2 in 30,
3 in 28 and 4 in 24. Inference has no random sampling (`score_kernel`,
`ensemble_scores`); the GraphSAGE layers aggregate with `index_add_`, which on CUDA uses
atomic additions whose order varies, so near-tied scores can reorder. Validation
reproduces top-5 0.9925 with lookup and fallback; ensemble tau is 0.8423 on this pass
vs 0.8432 on CPU. The submitted `out/submission_final.csv` was verified separately by
resubmission (see `report/analysis/leaderboard/`).

`out/tile/submission_with_tile_rerun.csv` keeps placeholder layout rows (`0;1;2;...`),
like `out/tile/submission_with_tile.csv`. It is not a valid full submission.
`out/tile/tile_predictions.rerun.csv` is another GPU pass (724/844 equal to the saved file).

### Earlier CPU check

The saved `out/tile/predict_recomputed.txt` reports CPU inference with the three
saved checkpoints. Lookup and fallback enabled give 723/844 exact rankings and
732/844 identical unordered sets. Disabling either or both gives fewer matches;
these switches alone do not reproduce the saved artifact. The three checkpoint
epochs match the chosen epochs in `done_seedN.json`, while checkpoint-time and
final-evaluation metrics differ slightly (maximum absolute metric differences
approximately 0.000111, 0.000480 and 0.000431). These observations do not isolate
a cause on their own; the GPU rerun above does.

Lookup provenance was checked against `prepare.py`: validation twins come
from training kernels only; test twins come from training plus validation.
Thus test lookup may use validation measurements, whereas the reported
validation lookup does not use its own validation runtimes as lookup targets.

This checkout has no `data/` or processed tile kernels, so inference could not
be rerun here. A new diagnostic script is prepared; it does not train or
overwrite the saved outputs. On TC1, activate the original training environment
and set `SC4000_DATA` to the existing data folder, then run from the repo root:

```bash
mkdir -p logs
sbatch --partition=UGGPU-TC1 --qos=normal --gres=gpu:1 \
  --cpus-per-task=4 --mem=16G --time=06:00:00 \
  --output=logs/tile_reproduction_%j.out \
  --wrap='python report/scripts/check_tile_reproduction.py --device cuda --out "$HOME/tile_audit_cuda"'
```

The output directory must not already exist. The script records code/checkpoint/
processed-data hashes, software/device identity, validation metrics, all four
lookup/fallback combinations, per-kernel discrepancies, cutoff score gaps and
ensemble scores. It needs PyTorch, NumPy, pandas and SciPy from the training
environment. It has been syntax-checked locally, not executed against data.
Compare a CUDA run first; a corresponding CPU run can then isolate device
effects with identical code/data/settings. A positive match supports that
execution only; a mismatch still needs the original prediction logs or inputs.
