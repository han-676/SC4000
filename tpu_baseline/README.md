# Baseline (layout:nlp:default): TpuGraphs-style GraphSAGE in our pipeline

**Current source of truth:** use `main` and [results/README.md](results/README.md).
All three sweeps are complete and the reviewed interpretation is in the report.
The dated notes below preserve runner history; no combined 512/4 or final
100-epoch result is inferred, and no further training is requested.

**2026-11-06 — LR sweep complete:** `giahan001` finished Job 1 (job 72481; LR 0.001/0.0003/0.003, five folds each, width 256, depth 2, 50 epochs). No setting passes the decision rule, so the recommendation is to keep LR 0.001. See the [LR handoff](results/LR_SWEEP_giahan001.md). Team acceptance and the combined tuning/final-run decision remain pending.

**2026-11-05 — width and depth sweeps complete:** `vanthang001` finished jobs 72296 and 72435. The [combined handoff](results/WIDTH_DEPTH_SWEEPS_vanthang001.md) records six settings, the original full-precision CSV, and separate recommendations for width 512 and depth 4. That joint configuration remains untested. See [results/README.md](results/README.md) for Git LFS retrieval and checksum verification. Team acceptance and the combined tuning/final-run decision remain pending.

**Width-only delivery superseded:** job 72296's four widths are included unchanged in the combined width/depth archive. Its duplicate ZIP and handoff were removed from the current tree; see [results/README.md](results/README.md).

`baseline.py` is built from our best-model script (`tpu_nlp_default/tpu_nlp.py`).

**Kept identical:** data loading, folds, training recipe and evaluation.

**Changed:** the features and the model.

| | Baseline (this folder) | Best model (TGraph) |
|---|---|---|
| Data | dedup, 1-hop pruning, 10k config cap | same |
| Numeric node features | z-score | same |
| Opcode | embedding 16 | same |
| **Layout + config values** | **raw numbers** concatenated to the node vector (as in the data; zeros for non-configurable nodes) | shared categorical embedding, −1 padding, configurable flag |
| **Graph layer** | **plain GraphSAGE**: `h + GELU(W [h ; mean of neighbours])` | sum + L2 norm, instance norm, SE, cross-config attention |
| Depth × width | 2 × 256 (tunable 2/3/4 × 64/128/256/512) | 2 × 256 |
| Pooling + head | mean pool → linear | same |
| Loss | pairwise hinge | same |
| Recipe | AdamW, lr 1e-3 (tunable), 5% warm-up, cosine, clipping 1.0, 50 epochs, 64 configs/step | same |
| Evaluation | 5 folds by family (same folds: `DATA_SEED=42`), 1,000 / 3,000 rows | same |

**No TTA:** the baseline scores each config on its own, so shuffles and chunk size don't change its scores. The check
stage verifies this.

**New compared with the best-model script:**
- per-step log `steps_<tag>.csv` (loss, gradient norm before clipping, clipped flag, lr);
- last-epoch evaluation next to the best epoch;
- seconds per epoch, peak GPU memory and configs per step recorded;
- one output folder per setting, with a guard against mixing settings;
- the `tune` / `tune_report` stages.

```
tpu_baseline/
  baseline.py      all code: --stage check | train --fold k | predict | tune | tune_report
  quick_check.sh   quick check in the terminal (srun)
  run_cv.sh        5-fold CV in ONE job, 100 epochs, data loaded once (recommended)
  run_all.sh       5-fold CV as 2 lanes of fold jobs (older; can break under the 2-job limit)
  train_fold.sh    one fold job (started by run_all.sh)
  tune.sh          one tuning job (inner split)
  predict.sh       rebuild CV table + submission from finished folds
  status.sh        queue, latest logs, finished folds / tuning runs
  hp_lr.sh / hp_width.sh / hp_depth.sh / hp_configs.sh   one sweep job per hyperparameter (5-fold CV each)
  hp_common.sh     shared logic of the sweep jobs
  data/  logs/     out_<RUN_NAME>/  out_tune_*/   (created when running)
```

## 1. Upload (WinSCP) and check
1. Put this folder at `~/tpu_baseline`.
2. Copy the data: `~/tpu_nlp_default/data/npz` can be copied on the cluster instead of uploading again:
   ```bash
   mkdir -p ~/tpu_baseline/data && cp -r ~/tpu_nlp_default/data/npz ~/tpu_baseline/data/
   cp ~/tpu_nlp_default/data/sample_submission.csv ~/tpu_baseline/data/ 2>/dev/null || cp ~/tpu_nlp/data/sample_submission.csv ~/tpu_baseline/data/
   ```
   The result must be `~/tpu_baseline/data/npz/layout/nlp/default/{train,valid,test}/*.npz`.
3. PuTTY:
   ```bash
   cd ~/tpu_baseline && sed -i 's/\r$//' *.sh
   bash quick_check.sh                     # must end with CHECK OK
   ```

| Line | What to look for |
|---|---|
| top | `model: BASELINE | layout/config raw x1.0 | pad fix False | flag False | aggregation mean | 2 layers x 256` |
| [1] | folds OK; tuning inner split: train / tune-validation counts, `no shared family: OK` |
| [2] | config order OK; raw layout values e.g. `0..5`, config values `-1..5`, adjacency rows sum to `1.000..1.000` (mean) |
| [3] | params, memory per node × config, configs per step for the largest graph; `config scored independently of its list: OK` |
| [4] | loss falls, τ on unseen configs rises → `LEARNS`; gradient norm before clipping and % clipped |
| [5] | time per epoch, per fold, per tuning run |

To check memory and speed of a big setting before tuning: `EXTRA="--set N_LAYERS=4 HIDDEN=512" bash quick_check.sh`.

## 2. Tuning (inner split of fold 0's training graphs; reported fold graphs never used)
Each run: `EXTRA="--set ..." sbatch tune.sh` → `out_tune_lr<LR>_L<layers>_H<hidden>/tune_result.json`.
- **Only `LR`, `N_LAYERS` and `HIDDEN` may be set.** Anything else is refused.
- **Submit at most 2 jobs at a time** (QoS).
- **The default run** (lr 1e-3, 2 × 256) is part of stage 1.

**Stage 1: learning rate (2 × 256):**
```bash
sbatch tune.sh                                 # lr 1e-3 (default)
EXTRA="--set LR=3e-4" sbatch tune.sh
EXTRA="--set LR=3e-3" sbatch tune.sh           # submit after one of the first two finished
```
Then `source ~/tpu_nlp/activate_env.sh && python baseline.py --stage tune_report` → it picks the **cheapest run within
0.01 τ of the best**. Call that lr **LR\***.

**Stage 2: depth (LR\*, width 256):** the 2-layer run already exists from stage 1.
```bash
EXTRA="--set LR=<LR*> N_LAYERS=3" sbatch tune.sh
EXTRA="--set LR=<LR*> N_LAYERS=4" sbatch tune.sh
```
`tune_report` again → **L\***.

**Stage 3: width (LR\*, L\*):** the 256 run already exists.
```bash
EXTRA="--set LR=<LR*> N_LAYERS=<L*> HIDDEN=64"  sbatch tune.sh
EXTRA="--set LR=<LR*> N_LAYERS=<L*> HIDDEN=128" sbatch tune.sh
EXTRA="--set LR=<LR*> N_LAYERS=<L*> HIDDEN=512" sbatch tune.sh
```
`tune_report` → final choice **H\***. The full table is saved as `tune_report.csv`.

**Optional stage 4:** if the chosen size is far from 2 × 256, re-check the two lr values next to LR\*.

**Reading the report:**
- **`cfg_step` / `cfg_big`** = configs per training step (mean / largest graph). Bigger models get fewer configs on big
  graphs, which can lower τ for that reason alone. Read τ together with these columns.
- **`clipped`** = share of steps where gradient clipping triggered.

## 3a. Recommended: all 5 folds in ONE job (100 epochs)
```bash
sbatch run_cv.sh                      # -> out_baseline_e100/ : folds 0..4, 100 epochs each, data loaded once
bash status.sh baseline_e100
```
- **Why one job:** the account effectively runs one GPU job at a time, and the 2-lane scripts broke under the 2-job
  limit. One job loads the data once (~10 min) and runs the folds in order: ~10–12 min per fold at 5 s/epoch, about 1 h
  in total.
- **Resuming:** finished folds are skipped. If the 6 h limit comes close, the job saves its state, resubmits itself and
  continues.
- **Results:** the end of the log shows the CV table and `CV mean over all 218 held-out graphs`.
- **Other settings:** `EXTRA="--set RUN_NAME=<name> EPOCHS=100 ..." sbatch run_cv.sh`.

## 3. Final baseline runs (5-fold CV, reported numbers): older 2-lane method
```bash
bash run_all.sh                                                                     # L0  -> out_baseline/
EXTRA="--set RUN_NAME=baseline_tuned LR=<LR*> N_LAYERS=<L*> HIDDEN=<H*>" bash run_all.sh   # L0* -> out_baseline_tuned/
bash status.sh            # or: bash status.sh baseline_tuned
```
When all 5 folds finish, the log prints the CV table and `CV mean over all 218 held-out graphs`. It also writes
`out_<RUN_NAME>/submission_folds.csv`. Run L0 and L0\* one after the other (2-job limit).

**Outputs per run folder:**

| File | Content |
|---|---|
| `done_foldK.json` | per-graph τ (best and last epoch), interval, s/epoch, GPU memory, configs/step |
| `history_foldK.csv` | every 2 epochs: loss, val τ, train-graph τ, lr, grad norm, % clipped, s/epoch, GPU memory |
| `steps_foldK.csv` | every step: loss, grad norm before clipping, clipped, lr |
| `run_settings.json` | all settings of this folder (a different setting in the same folder is refused) |

## 4. Hyperparameter sweeps (one job per parameter, every setting = 5-fold CV × 50 epochs)
| Job | Settings | Fixed (environment variable) | Time (est.) |
|---|---|---|---|
| `hp_lr.sh` | lr **1e-3**, 3e-4, 3e-3 | width `HP_W`=256, depth `HP_D`=2, configs/step `HP_K`=64 | ~1.5–2 h |
| `hp_width.sh` | width 256, 128, 512, 64 | `HP_LR`, `HP_D`, `HP_K` | ~2–3 h |
| `hp_depth.sh` | depth 2, 3, 4 | `HP_LR`, `HP_W`, `HP_K` | ~2–3 h |
| `hp_configs.sh` | configs/step 64, 32, 128 | `HP_LR`, `HP_W`, `HP_D` | ~2 h |

**Each setting gets its own folder,** `out_hp_lr<lr>_w<width>_d<depth>_k<configs>/`.
- **Repeats are skipped:** a setting that already exists (e.g. width 256 in the width sweep = the lr winner) isn't run
  twice.
- **Resuming:** if a job nears 6 h, it resubmits itself and continues with the unfinished setting.
- **Shared code:** `hp_common.sh` holds the logic used by all four jobs.

**Order (each sweep uses the winners of the previous ones):**
```bash
cd ~/tpu_baseline && sed -i 's/\r$//' *.sh
sbatch hp_lr.sh                                            # 1. learning rate
python baseline.py --stage cv_report                       #    -> pick best lr (needs: source ~/tpu_nlp/activate_env.sh)
HP_LR=<best lr> sbatch hp_width.sh                         # 2. width
HP_LR=<best lr> HP_W=<best width> sbatch hp_depth.sh       # 3. depth
HP_LR=<..> HP_W=<..> HP_D=<best depth> sbatch hp_configs.sh   # 4. configs per step (optional)
```
You can also start all four at once with the defaults (each sweep around the default setting) instead of in order. The
2-job limit means only 2 sit in the queue at a time.

**`cv_report`** (login node, no GPU) prints every `out_hp_*` run. Columns:

| Column | Meaning |
|---|---|
| `mean_tau` | mean over all 218 held-out graphs |
| `fold_mean ± fold_std` | the 5 fold scores |
| `delta` | **paired per-graph difference** vs the default (`hp_lr0.001_w256_d2_k64`) |
| `ci_lo..ci_hi` | 95% family-bootstrap interval of `delta` |
| `better` / `worse` | number of graphs improved / worsened |
| `last_epoch_tau` | score of the last-epoch models |
| `sec_epoch`, `gpu_gb`, `params`, `cfg_step` / `cfg_big` | speed, memory, size, configs per step |

The table is saved as `hp_report.csv`. To compare against another reference:
`python baseline.py --stage cv_report --set REPORT_REF=hp_lr0.003_w256_d2_k64`.

**Decision rule:** prefer a setting only if `delta` > 0.01 **and** `ci_lo` > 0; otherwise keep the cheaper one.
Selecting on the same 5 folds slightly flatters the tuned baseline. That's the conservative direction for the
baseline-vs-best-model comparison, but say so in the report.

## Troubleshooting
| Message | Fix |
|---|---|
| `bad interpreter ^M` | `sed -i 's/\r$//' *.sh` |
| `no layout/ folder` | check `data/npz/layout/nlp/default/train` |
| `REFUSED: ... different settings` | use another `RUN_NAME`, or delete that `out_*` folder |
| `tune stage only allows overriding ...` | in `tune.sh` only `LR`, `N_LAYERS`, `HIDDEN` |
| `CUDA out of memory` (traceback) | very large setting; the sizer normally prevents it. Report it |
| OOM *warnings* in `.err` | normal: PyTorch frees its cache and retries; only a Python traceback is a real error |
