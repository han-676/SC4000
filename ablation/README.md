# TGraph ablation package: layout:nlp:default

Implements handoff v3.2 (`TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`; read it first). Person 1 owns everything
outside the two marked regions in `tpu_nlp.py`.

## Files
| File | What |
|---|---|
| `tpu_nlp.py` | the pipeline + stages `manifest identity prepare check train rescore a0dump predict full` |
| `evaluation_manifest.npz`, `fold_manifest.csv` | made once by Person 1 (`sbatch manifest.sh`); ship in every package and result |
| `run_variant.sh <V>` | prepare → submit the fold chain (jobs `ab_<V>_f<K>`) |
| `train_fold.sh` | one fold; resubmits itself on exit 3, then starts the next fold |
| `check_variant.sh <V>` | interactive GPU quick check, ends with `CHECK OK` (log in `logs/check_*`) |
| `identity_all.sh` | CPU identity validation of all 21 presets (login node) |
| `status.sh <V>` | queue + finished folds |
| `rescore.sh` | C-series: `sbatch --export=ALL,VARIANT=a0_full,CHUNK=64,TTA=1 rescore.sh` |
| `package_results.sh <V>` | `~/result_<V>.zip` (section 10) |
| `compare_a0.py` | freeze check: A0 dumps of v0 vs v1 |
| `ablation_table.py` | section-12 analysis on the returned archives |
| `setup_env.sh` | one-time env → `~/tpu_nlp/activate_env.sh`, ends with `ENV OK` |

## Where this source deviates from the handoff (announced by Person 1)
1. **Base source.** The old nlp:default `tpu_nlp.py` was not available. This file is derived from the
   layout:xla:default cluster script (`tpu_xla_default.zip`), with `COLLECTION="layout:nlp:default"`, `EPOCHS=50`,
   `EVAL_CHUNK=64`, `CONFIGS_PER_GRAPH=64` and `FULL_EPOCHS=100`. The xla and nlp packages differed only in these
   constants (see the xla README). A0 is rerun from this source anyway; the old 0.558 run stays a reference only.
2. **Parameter counts are per fold.** `DROP_ZERO_STD` drops the numeric columns that are constant on a fold's
   *training* graphs, so the width of `f_in[0]` can differ by fold. `--stage manifest` stores each fold's input width.
   `experiment.json` records `param_count_total` / `param_count_effective` as `{fold: count}`; `inactive_params` is
   the same in every fold.
3. **One fold lane by default.** TC1 QoS `normal` allows 1 running GPU job, 2 submitted jobs, 64 GB and 20 CPUs per
   user (checked with `sacctmgr`). With two lanes, a finishing fold submits its successor while the other lane's job
   is still pending: 3 submitted jobs, so the submit is rejected. `run_variant.sh <V>` therefore runs folds
   0→1→2→3→4 in one chain, which gives the same throughput with 1 GPU. This leaves one slot free for
   `check_variant.sh` / `rescore.sh`. `run_variant.sh <V> 2` restores the two lanes.
4. **No automatic test prediction** after the 5th fold; `--stage predict` still exists.
5. **A one-config graph** gets 1 config per step (`Sizer.k` minimum is `min(2, configs)`; handoff section 5 pitfall).
6. **Environment:** a venv on the `python/3.11` module. Conda fails on the NFS home ("Too many levels of symbolic
   links" while unpacking ncurses).

## Rules the code enforces
- `--set` accepts only `VARIANT=<preset>`; `--stage rescore` may also set `EVAL_CHUNK` / `FINAL_TTA`.
- `out_<VARIANT>/experiment.json` is written once, by `prepare`. Train and rescore refuse to run if any identity
  field differs: variant, collection, the 4 hashes, seeds or settings.
- Every job writes its own `out_<V>/runs/fold<K>_<jobid>.json`. Rescore files `rescore/chunk<C>_tta<T>.json` are
  never overwritten.
- Train and rescore assert that their evaluation rows and scoring permutations equal `evaluation_manifest.npz`.
- `check` runs the structural gradient check of section 6.7 (`INACTIVE_ATOL=1e-7`, `ACTIVE_MIN=1e-10`). In skeleton
  v0, `a1_no_cross` / `a3_no_edges` / `a4_numeric` fail it until the P2/P3 regions are implemented; that is expected.

## Person 1 order of work
```bash
bash setup_env.sh                                  # once
sbatch manifest.sh                                 # once, after the data upload -> MANIFEST OK
bash identity_all.sh && bash check_variant.sh a0_full
# publish skeleton_v0.zip + hashes; after the P2/P3 regions: merge, freeze checks (handoff 7.3), frozen_v1.zip
bash run_variant.sh a0_full                        # then a0_seed1, a0_seed2 (one variant at a time)
sbatch --export=ALL,VARIANT=a0_full,CHUNK=64,TTA=1 rescore.sh      # C1; C2: CHUNK=32 / 128 with TTA=10
python ablation_table.py ~/ablation_results/*.zip --out ~/ablation_report
```
