# Baseline tuning guide: 3 jobs (learning rate, width, depth)

**Latest handoff (2026-11-06):** `giahan001` completed Job 1 (learning rate, 72481). No setting passes the decision rule, so the recommendation is to keep LR 0.001. See [LR-sweep results](results/LR_SWEEP_giahan001.md). All three jobs are now complete; the final 100-epoch run isn't established by this handoff.

**Width and depth handoff (2026-11-05):** `vanthang001` completed Job 2 (width, 72296) and Job 3 (depth, 72435), both at the default LR 0.001. The depth job reused the completed width-256/depth-2 default. [Combined width/depth results](results/WIDTH_DEPTH_SWEEPS_vanthang001.md) provides all six settings and the original `hp_report.csv`; [retrieval instructions](results/README.md) include the Git LFS download for the combined ZIP. Separate recommendations are width 512 and depth 4; their combination is untested. LR-sweep completion and the final 100-epoch run are not established by this handoff.

**Earlier width-only handoff (2026-11-05):** Job 2, account `vanthang001`, job 72296, finished all four widths with five folds each at the default learning rate. [Width-sweep results](results/WIDTH_SWEEP_vanthang001.md) preserves that original record. The combined handoff above is the current delivery; code and scripts remain unchanged.

**Model:** the **baseline** (`baseline.py`: raw layout/config numbers, plain GraphSAGE with mean aggregation).
**Data:** `layout:nlp:default`.
**Each setting** = full **5-fold CV, 50 epochs**, giving a mean τ over 218 graphs, the 5 fold scores and per-graph
results.

| Job | Script | Settings tested | Fixed at | Time (est.) |
|---|---|---|---|---|
| **1. Learning rate** | `hp_lr.sh` | lr **1e-3** (default), 3e-4, 3e-3 | width 256, depth 2 | ~1.5–2 h |
| **2. Width** | `hp_width.sh` | hidden **256**, 128, 512, 64 | lr 1e-3, depth 2 | ~2–3 h |
| **3. Depth** | `hp_depth.sh` | layers **2**, 3, 4 | lr 1e-3, width 256 | ~2–3 h |

- **The three jobs are independent:** each varies one setting around the **default** (lr 1e-3, width 256, depth 2,
  64 configs/step). They can run at the same time on **three different accounts** (one per person), or one after
  another on one account.
- **Optional 4th job:** `hp_configs.sh` (configs per step 64 / 32 / 128), run the same way.

---

## Part A: setup (once per account)

### A1. Upload the code (WinSCP)
1. Unzip `tpu_baseline.zip` on your PC. You get a folder `tpu_baseline`.
2. In WinSCP, open your home folder on the right side (`/tc1home/UG/<your user>/`) and drag the **`tpu_baseline`
   folder** there, giving `~/tpu_baseline`.
   - **Don't** drag it *into* an existing `~/tpu_baseline`; that creates `~/tpu_baseline/tpu_baseline`.
   - To update an existing folder, drag only the **files** into it.

The folder contains:
```
tpu_baseline/
  baseline.py      all code (stages: check, cv, cv_report, ...)
  hp_common.sh     shared logic of the tuning jobs
  hp_lr.sh  hp_width.sh  hp_depth.sh  hp_configs.sh     one tuning job per hyperparameter
  run_cv.sh        one fixed 5-fold run (used after tuning)
  quick_check.sh  status.sh  setup_env.sh  README.md  TUNING_GUIDE.md
  data/  logs/
```

### A2. Data
**If you already have nlp:default on the cluster** (e.g. in `~/tpu_nlp_default`), copy it, no upload needed:
```bash
mkdir -p ~/tpu_baseline/data && cp -r ~/tpu_nlp_default/data/npz ~/tpu_baseline/data/
cp ~/tpu_nlp_default/data/sample_submission.csv ~/tpu_baseline/data/
```
**Otherwise upload with WinSCP:**
1. Create `~/tpu_baseline/data/npz/layout/nlp/` on the cluster.
2. Drag the **`default`** folder (from the Kaggle data: `npz_all/npz/layout/nlp/default`, with `train`, `valid`,
   `test` inside) into it.
3. Drag `sample_submission.csv` into `~/tpu_baseline/data/`.

**Check (PuTTY):**
```bash
cd ~/tpu_baseline
ls data/npz/layout/nlp/default                    # train  valid  test
ls data/npz/layout/nlp/default/train | wc -l      # 198
ls data/npz/layout/nlp/default/valid | wc -l      # 20
ls data/sample_submission.csv
```

### A3. Environment and quick check
```bash
cd ~/tpu_baseline && sed -i 's/\r$//' *.sh       # remove Windows line endings
bash setup_env.sh                                  # ends with ENV OK (skips the install if already set up)
bash quick_check.sh                                # ~10-15 min, must end with CHECK OK and "LEARNS"
```

---

## Part B: the three tuning jobs

**General rules:**
- **Submit at most 2 jobs per account at a time.** The queue allows 2; one runs while the other waits.
- **Each setting writes to its own folder,** `out_hp_lr<lr>_w<width>_d<depth>_k<configs>/`. A setting that already
  exists is skipped automatically: the default `hp_lr0.001_w256_d2_k64` is part of all three jobs but runs only once
  per account.
- **Time limit:** if a job nears the 6 h limit, it resubmits itself and continues.

### Job 1: learning rate
```bash
cd ~/tpu_baseline
sbatch hp_lr.sh
```
Runs, in order: `hp_lr0.001_w256_d2_k64` (default), `hp_lr0.0003_w256_d2_k64`, `hp_lr0.003_w256_d2_k64`.

### Job 2: width (hidden size)
```bash
cd ~/tpu_baseline
sbatch hp_width.sh
```
Runs: width 256 (default), 128, 512, 64, i.e. `hp_lr0.001_w<width>_d2_k64`.

### Job 3: depth (number of GraphSAGE layers)
```bash
cd ~/tpu_baseline
sbatch hp_depth.sh
```
Runs: depth 2 (default), 3, 4, i.e. `hp_lr0.001_w256_d<depth>_k64`.

**Alternative, if one person runs everything in order:** use the winners of the earlier jobs, e.g.
`HP_LR=3e-3 sbatch hp_width.sh`, then `HP_LR=3e-3 HP_W=512 sbatch hp_depth.sh`.

### Watching progress
```bash
squeue -u $USER                                    # hp_lr / hp_width / hp_depth: R = running, PD = waiting
tail -n 5 $(ls -t logs/hp_*.out | head -1)         # latest lines of the newest job log
grep -h "^===\|fold . done in\|CV mean" logs/hp_*.out
```
Each setting prints `=== hp_...` at its start, `fold k done in ...` for each fold, and `CV mean over all 218 held-out
graphs` at the end. When a job has finished all its settings, its log ends with `=== sweep finished` and the
comparison table.

---

## Part C: collect and compare

### C1. Each person packs their results (small: no resume states)
```bash
cd ~/tpu_baseline
zip -r ~/hp_results_$USER.zip out_hp_* logs/hp_* hp_report.csv -x "*/state_*.pt"
```
Download `~/hp_results_<user>.zip` with WinSCP and send it to the person doing the analysis (Person 1).

### C2. Person 1 combines and reports
Upload all zips to Person 1's `~/tpu_baseline/`, then:
```bash
cd ~/tpu_baseline
for z in hp_results_*.zip; do unzip -n "$z"; done      # -n: never overwrite an existing folder
source ~/tpu_nlp/activate_env.sh
python baseline.py --stage cv_report
```
The default run exists on every account; `unzip -n` keeps the first copy. The report table (also saved as
`hp_report.csv`):

| Column | Meaning |
|---|---|
| `mean_tau` | mean τ over the 218 held-out graphs |
| `fold_mean ± fold_std` | the 5 fold scores (fold std = spread across folds) |
| `delta`, `ci_lo..ci_hi` | **paired per-graph difference** vs the default, with a 95% family-bootstrap interval |
| `better` / `worse` | number of graphs where the setting is better / worse than the default |
| `last_epoch_tau` | score of the last-epoch models |
| `sec_epoch`, `gpu_gb`, `params`, `cfg_step` / `cfg_big` | cost; configs per step (big models get fewer configs on large graphs) |

**Decision rule (per hyperparameter):** choose a setting over the default only if `delta` > 0.01 **and** `ci_lo` > 0.
Otherwise keep the default or the cheaper setting (`sec_epoch`).

**Fair comparison across accounts:** all accounts use the same code, data, folds (`DATA_SEED=42`) and seed, so results
are directly comparable. Small GPU-to-GPU differences are within noise.

---

## Part D: after tuning
1. **Combine the winners** into one tuned baseline (L0\*) and run it **once at 100 epochs**, the setting used for the
   final comparison with the best model:
   ```bash
   EXTRA="--set RUN_NAME=baseline_tuned_e100 EPOCHS=100 LR=<best lr> HIDDEN=<best width> N_LAYERS=<best depth>" sbatch run_cv.sh
   ```
   Never put a comma inside `EXTRA`.
2. **Report:** the default baseline (L0, `out_baseline_e100`) and the tuned baseline (L0\*), next to the best model.
   - **All tuning results go in the report,** not only the winners.
   - **Selection bias:** the settings were chosen on the same 5 folds, so L0\* is slightly optimistic. This favours the
     baseline, so the baseline-vs-best-model gap is, if anything, understated.

---

## Troubleshooting
| Problem | Fix |
|---|---|
| `bad interpreter ^M` or `$'\r': command not found` | `sed -i 's/\r$//' *.sh` |
| `sbatch: error: Unable to open file` | you're not in `~/tpu_baseline`, or the files are in a nested `tpu_baseline/tpu_baseline` |
| `no layout/ folder` | check `data/npz/layout/nlp/default/train` |
| job stays `PD (Priority)` | GPUs busy; it starts on its own |
| `QOSMaxSubmitJobPerUserLimit` | already 2 jobs queued; wait until one finishes |
| `REFUSED: ... different settings` | a folder with that name was made with other settings; delete it or rename |
| `setting '...' FAILED` | send the last 30 lines of the log: `tail -n 30 logs/hp_*_<jobid>.out logs/hp_*_<jobid>.err` |
| `CUDACachingAllocator ... OOM` *warnings* in `.err` | normal; only a Python traceback is an error |
