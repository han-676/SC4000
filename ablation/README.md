# TGraph ablation package: layout:nlp:default

Implements handoff v3.2 (`TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`; read it first). Person 1 owns everything
outside the two marked regions in `tpu_nlp.py`.

## Files
| File | What |
|---|---|
| `tpu_nlp.py` | the pipeline + stages `manifest identity prepare check train rescore a0dump predict full` |
| `evaluation_manifest.npz`, `fold_manifest.csv` | **already generated** (job 71766, `MANIFEST OK`); immutable, ship in every package and result |
| `env_lock.txt`, `env_check.py` | exact environment (58 packages) that passed jobs 71766 / 71770; `python env_check.py` → `ENV OK` |
| `setup_env.sh` | builds / repairs `~/tpu_nlp/venv` to `env_lock.txt` and verifies it → `ENV OK` |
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

## Status of the source (F1: team decision pending)
Handoff section 5 says the historical nlp:default source (the 0.558 run) is in
`teammate_handoff_20261024/layout_nlp_default/`. Person 1 could not find it: not on Person 1's TC1 account, in any
branch of the repo, or anywhere else this account can read. This `tpu_nlp.py` is therefore a **reconstruction**
derived from the layout:xla:default cluster script (`tpu_xla_default.zip`), with `COLLECTION="layout:nlp:default"`,
`EPOCHS=50`, `EVAL_CHUNK=64`, `CONFIGS_PER_GRAPH=64` and `FULL_EPOCHS=100`. The xla README lists these constants as
the only differences between the packages.

Until the team records a decision (see the progress note), the following holds:
- A0 is **rerun** from this source and is the **only** reference for A1–A6.
- 0.558 is historical context only.
- An absolute comparison between this A0 and the historical model is **not** a controlled ablation.

If someone has the historical folder, Person 1 compares it with this source before the freeze. If that changes
preprocessing, folds, evaluation rows or A0 behaviour, the manifests are regenerated in a new, unpublished package.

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
4. **A one-config graph** gets 1 config per step (`Sizer.k` minimum is `min(2, configs)`; handoff section 5 pitfall).
5. **Environment:** a venv on the `python/3.11` module, pinned by `env_lock.txt`. Conda fails on the NFS home ("Too
   many levels of symbolic links" while unpacking ncurses).
6. **Scoring permutations** are not stored in the manifest; a sha256 per graph is stored instead (`final_perm_sha256`)
   and asserted on use. This keeps the manifest at 6.4 MB instead of ~80 MB.
7. **Gradient-check headroom:** on the V100, `f_out.bias` showed |grad| 4.8e-8 against `INACTIVE_ATOL=1e-7`
   (mathematically zero; floating-point residue). If a check fails *only* on `f_out.bias`, report it to Person 1; do
   not change the tolerance locally.

## Rules the code enforces
- `--set` accepts only `VARIANT=<preset>`; `--stage rescore` may also set `EVAL_CHUNK` / `FINAL_TTA`.
- `out_<VARIANT>/experiment.json` is written once, by `prepare`. Train and rescore refuse to run if any identity
  field differs: variant, collection, the 4 hashes, seeds or settings.
- Every job writes its own `out_<V>/runs/fold<K>_<jobid>.json`. Rescore files `rescore/chunk<C>_tta<T>.json` are
  never overwritten.
- Train and rescore assert that their evaluation rows and scoring permutations equal `evaluation_manifest.npz`.
- `check` runs the structural gradient check of section 6.7 (`INACTIVE_ATOL=1e-7`, `ACTIVE_MIN=1e-10`). In skeleton
  v0, `a1_no_cross` / `a3_no_edges` / `a4_numeric` fail it until the P2/P3 regions are implemented; that is expected.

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
bash make_release.sh skeleton_v0_1 logs/ab_manifest_71766.out logs/check_a0_full_<time>.log logs/identity_all_<time>.log
# after the P2/P3 regions: merge, freeze checks (handoff 7.3), make_release.sh frozen_v1 <logs>
bash run_variant.sh a0_full                        # then a0_seed1, a0_seed2 (one variant at a time)
sbatch --export=ALL,VARIANT=a0_full,CHUNK=64,TTA=1 rescore.sh      # C1; C2: CHUNK=32 / 128 with TTA=10
python ablation_table.py ~/ablation_results/*.zip --out ~/ablation_report
```

## Protocol owner only: regenerating the manifests
`sbatch manifest.sh` refuses while either manifest exists. Regenerating creates a **new package identity** (new
`eval_hash` / `fold_hash`). Do it only before a package is published, or after formally invalidating the previous
package and every output made with it, and announce it to the team. Never delete a published manifest silently.
