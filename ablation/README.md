# TGraph ablation package: layout:nlp:default

Implements handoff v3.2 (`TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`; read it first). Person 1 owns everything
outside the two marked regions in `tpu_nlp.py`.

**2026-11-04: A3-removal candidate prepared; frozen v2 is not yet published.** The working source retains A1/A2/A4/A5/A6 with message passing always enabled. The original `frozen_v1.zip` and its 21-preset evidence remain unchanged. Do not start official runs from the current candidate or the old-scope package. Person 1 must validate and publish frozen v2; see `A3_REMOVAL.md`.

## Files
| File | What |
|---|---|
| `tpu_nlp.py` | the pipeline + stages `manifest identity prepare check train rescore a0dump predict full` |
| `evaluation_manifest.npz`, `fold_manifest.csv` | **already generated** (job 71766, `MANIFEST OK`); immutable, ship in every package and result |
| `env_lock.txt`, `env_check.py` | the historical environment (36 packages, torch 2.14.1+cu126); `python env_check.py` → `ENV OK` |
| `SOURCE_COMPARISON.md` | historical nlp:default source vs this source: every difference and its reason |
| `setup_env.sh` | verifies an existing `~/tpu_nlp/activate_env.sh` (never overwrites it) or builds `~/tpu_nlp/venv_hist` → `ENV OK` |
| `check_variant.sh <V>` | GPU quick check; exit 0 only when the log ends with `CHECK OK` (log in `logs/check_*`) |
| `identity_all.sh` | CPU identity validation of all 18 presets (login node) |
| `run_variant.sh <V>` | env check → prepare → submit the fold chain (jobs `ab_<V>_f<K>`); non-zero if any step fails |
| `train_fold.sh` | one fold; exit 3 → resubmit, exit 0 → next fold, anything else → job fails, no successor |
| `status.sh <V>` | queue + finished folds |
| `rescore.sh` | C-series: `sbatch --export=ALL,VARIANT=a0_full,CHUNK=64,TTA=1 rescore.sh` |
| `package_results.sh <V>` | `~/result_<V>.zip` (section 10); refuses if source/manifests differ from `experiment.json` |
| `compare_a0.py` | freeze check: A0 dumps of v0 vs v1 |
| `ablation_table.py` | section-12 analysis; refuses archives whose source, manifests or `MANIFEST.txt` entries don't match |
| `tests/test_wrappers.sh` | failure-propagation tests of the job wrappers (fake `python`/`sbatch`/`srun`, no GPU, no training) |
| `make_release.sh` | Person 1: release zip + `RELEASE_SHA256.txt`; never overwrites an existing release |

## Source (F1 resolved)
The historical nlp:default source (the 0.558 run) is in the Git-LFS archive `outputs/teammate_handoff_20261024.tar.gz`
on `main` (handoff section 5). The archive and its `layout_nlp_default/tpu_nlp.py` were verified against the handoff
checksums, and this `tpu_nlp.py` was compared with it function by function: see `SOURCE_COMPARISON.md`. The model,
data pipeline, loss and optimiser are byte-identical. The folds are identical for 218/218 graphs. Every remaining
difference is a planned protocol change (seed split, per-graph scoring shuffles, unconditional `merge`, 50 epochs,
manifests and identities).
- A0 is **rerun** from this source and is the only reference for A1, A2, A4, A5 and A6.
- 0.557888 is historical context only; A0 vs the historical model is **not** a controlled comparison.

## Other deviations from the handoff
1. **Parameter counts are per fold.** `DROP_ZERO_STD` drops the numeric columns that are constant on a fold's
   *training* graphs, so the width of `f_in[0]` can differ by fold. It is 30 in all 5 folds (only 29 of 134 numeric
   features vary in nlp:default). `experiment.json` records `param_count_total` / `param_count_effective` as
   `{fold: count}`; `inactive_params` is the same in every fold.
2. **One fold lane by default.** TC1 QoS `normal` allows 1 running GPU job, 2 submitted jobs, 64 GB and 20 CPUs per
   user (`sacctmgr`). With two lanes, a finishing fold submits its successor while the other lane's job is still
   pending: 3 submitted jobs, so the submit is rejected. `run_variant.sh <V>` runs folds 0→1→2→3→4 in one chain,
   which gives the same throughput with 1 GPU and leaves a slot for checks. `run_variant.sh <V> 2` gives two lanes.
3. **No automatic test prediction** after the 5th fold; `--stage predict` still exists.
4. **Environment:** `env_lock.txt` is the historical `environment_freeze.txt` (torch 2.14.1+cu126, numpy 2.2.6,
   pandas 2.3.3, scipy 1.15.3), on a venv with the `python/3.11` module (3.11.14; the archive does not record the
   Python version). Conda fails on the NFS home ("Too many levels of symbolic links" while unpacking ncurses).
   `setup_env.sh` reuses an existing `~/tpu_nlp/activate_env.sh` only if it passes `env_check.py`, and never
   overwrites it.
5. **Scoring permutations** are not stored in the manifest; a sha256 per graph is stored instead (`final_perm_sha256`)
   and asserted on use. This keeps the manifest at 6.4 MB instead of ~80 MB.
6. **Gradient-check headroom:** on the V100, `f_out.bias` showed |grad| 4.8e-8 (torch 2.5.1) and 6.0e-8 (torch 2.14.1)
   against `INACTIVE_ATOL=1e-7` (mathematically zero; floating-point residue). If a check fails *only* on `f_out.bias`, report it to Person 1; do
   not change the tolerance locally.

## Rules the code enforces
- `--set` accepts only `VARIANT=<preset>`; `--stage rescore` may also set `EVAL_CHUNK` / `FINAL_TTA`.
- `out_<VARIANT>/experiment.json` is written once, by `prepare`. Train and rescore refuse to run if any identity
  field differs: variant, collection, the 4 hashes, seeds or settings.
- Every job writes its own `out_<V>/runs/fold<K>_<jobid>.json`. Rescore files `rescore/chunk<C>_tta<T>.json` are
  never overwritten.
- Train and rescore assert that their evaluation rows and scoring permutations equal `evaluation_manifest.npz`.
- `check` runs the structural gradient check with `INACTIVE_ATOL=1e-7`, `ACTIVE_MIN=1e-10`. Historical frozen-v1 checks are recorded in `PROGRESS.md`; candidate-v2 GPU checks are pending.

## Candidate v2: release procedure

Current candidate `source_hash`: `b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3`.
Data/fold/evaluation hashes and the environment lock are unchanged. Full instructions and the historical frozen-v1 checksum are in `A3_REMOVAL.md`.

Person 1 runs `bash check_freeze_v2.sh` on TC1 (18 CPU identities, 8 mandatory GPU checks plus A1/A4 seed-1 smoke checks). Then compare A0 against skeleton v0.2 on the same GPU. Publish `frozen_v2.zip` with its actual checksum and all check logs only after every gate passes. Never overwrite frozen v1.

After publication, each teammate extracts frozen v2 into a fresh directory, verifies `RELEASE_SHA256.txt`, provides canonical data, runs `bash setup_env.sh`, and checks A0 plus assigned variants with `</dev/null`. All four identities must equal the new publication. Do not train from a patched development copy.

| Person | Official order after frozen-v2 preflight |
|---|---|
| P1 | `a0_full`, `a0_seed1`, `a0_seed2`, then C-series rescoring |
| P2 | `a1_no_cross`, `a2_no_se` |
| P3 | `a4_numeric`, `a5_no_instnorm`, `a6_no_padfix` |

Run one variant at a time with `bash run_variant.sh <variant>`, waiting for 5/5 folds before the next variant. Optional repeats require Person 1's authorization. Result packages must use the same frozen-v2 source and identities.

## Protocol owner only: regenerating the manifests
`sbatch manifest.sh` refuses while either manifest exists. Regenerating creates a **new package identity** (new
`eval_hash` / `fold_hash`). Do it only before a package is published, or after formally invalidating the previous
package and every output made with it, and announce it to the team. Never delete a published manifest silently.
