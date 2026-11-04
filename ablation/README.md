# TGraph ablation package: layout:nlp:default

Implements handoff v3.2 (`TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`; read it first). Person 1 owns everything
outside the two marked regions in `tpu_nlp.py`.

**2026-11-04: frozen v1 is published (`frozen_v1.zip`, tag `frozen-v1`).** It is skeleton v0.2 + the P2 and P3 regions. All section 7.3 freeze checks passed; evidence is in `release_logs/`. Official runs use this package only, and nobody edits the source (handoff 7.3). See "Frozen v1: approved commands" below.

## Files
| File | What |
|---|---|
| `tpu_nlp.py` | the pipeline + stages `manifest identity prepare check train rescore a0dump predict full` |
| `evaluation_manifest.npz`, `fold_manifest.csv` | **already generated** (job 71766, `MANIFEST OK`); immutable, ship in every package and result |
| `env_lock.txt`, `env_check.py` | the historical environment (36 packages, torch 2.14.1+cu126); `python env_check.py` → `ENV OK` |
| `SOURCE_COMPARISON.md` | historical nlp:default source vs this source: every difference and its reason |
| `setup_env.sh` | verifies an existing `~/tpu_nlp/activate_env.sh` (never overwrites it) or builds `~/tpu_nlp/venv_hist` → `ENV OK` |
| `check_variant.sh <V>` | GPU quick check; exit 0 only when the log ends with `CHECK OK` (log in `logs/check_*`) |
| `identity_all.sh` | CPU identity validation of all 21 presets (login node) |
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
- A0 is **rerun** from this source and is the only reference for A1–A6.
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
- `check` runs the structural gradient check of section 6.7 (`INACTIVE_ATOL=1e-7`, `ACTIVE_MIN=1e-10`). Frozen v1 passes it for all 9 mandatory presets and the 2 combined repeats.

## Frozen v1: approved commands
Published identities (every hash must match, otherwise stop and tell Person 1):
```text
source_hash         d614b5e3d98bb65ffa460788e3950d40d480d2fbd480c433da975931409c99f0
data_manifest_hash  74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9
fold_hash           c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d
eval_hash           e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a
```
Preflight (everyone, own TC1 account):
```bash
unzip frozen_v1.zip -d ~ && cd ~/tpu_ablation && sed -i 's/\r$//' *.sh tests/*.sh
sha256sum -c RELEASE_SHA256.txt --quiet        # before adding data
# data in data/npz/layout/nlp/default/{train,valid,test} + data/sample_submission.csv
bash setup_env.sh                              # ENV OK (only if ~/tpu_nlp/activate_env.sh does not exist)
bash check_variant.sh a0_full </dev/null       # CHECK OK and the 4 hashes above
bash check_variant.sh <each assigned variant> </dev/null
```
Official runs, one variant at a time (start the next only when `bash status.sh <variant>` shows 5/5 folds):
| Person | Order |
|---|---|
| P1 | `a0_full`, `a0_seed1`, `a0_seed2`, then C-series rescoring |
| P2 | `a3_no_edges`, `a1_no_cross`, `a2_no_se` |
| P3 | `a4_numeric`, `a5_no_instnorm`, `a6_no_padfix` |
```bash
bash run_variant.sh <variant>
```
Optional `<variant>_seed1` / `_seed2` repeats run only with Person 1's written authorization (handoff section 12).

## Persons 2 and 3 (on skeleton v0)
```bash
# unzip the release to ~/tpu_ablation; data in data/npz/layout/nlp/default/{train,valid,test} + data/sample_submission.csv
cd ~/tpu_ablation && sed -i 's/\r$//' *.sh tests/*.sh
bash setup_env.sh                       # ENV OK with the versions in env_lock.txt
bash check_variant.sh a0_full           # CHECK OK; the 4 hashes must equal the published ones, otherwise stop
# edit ONLY your marked region, then check a0_full + your variants and send Person 1 the region diff + logs/check_*.log
```
Do not run `manifest.sh`: the manifests are shipped. Do not train from skeleton v0 or a patched copy.

## Person 1 order of work (manifests already done: job 71766)
```bash
bash identity_all.sh && bash check_variant.sh a0_full && bash tests/test_wrappers.sh
bash make_release.sh skeleton_v0_2 logs/ab_manifest_71766.out logs/check_a0_full_<time>.log logs/identity_all_<time>.log
# after the P2/P3 regions: merge, freeze checks (handoff 7.3), make_release.sh frozen_v1 <logs>
bash run_variant.sh a0_full                        # then a0_seed1, a0_seed2 (one variant at a time)
sbatch --export=ALL,VARIANT=a0_full,CHUNK=64,TTA=1 rescore.sh      # C1; C2: CHUNK=32 / 128 with TTA=10
python ablation_table.py ~/ablation_results/*.zip --out ~/ablation_report
```

## Protocol owner only: regenerating the manifests
`sbatch manifest.sh` refuses while either manifest exists. Regenerating creates a **new package identity** (new
`eval_hash` / `fold_hash`). Do it only before a package is published, or after formally invalidating the previous
package and every output made with it, and announce it to the team. Never delete a published manifest silently.
