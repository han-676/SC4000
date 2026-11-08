# Tile model ablations on TC1: how to run them

**Main-branch status (2026-11-09):** all variants and seeds are complete and
their evidence is in `out/tile_ablations/` and `report/analysis/tile/`. The
instructions below preserve the reproduction workflow; they do not request
new training. Script paths now use `tile_ablation/`, separate from the frozen
layout A-series under `ablation/`.

This guide is for teammates who train part of the tile:xla ablation study on their own TC1 account. You need:
NTU network or VPN access to TC1, read access to the GitHub repo, and the raw competition npz files already in your
TC1 home folder. Everything else is set up by the scripts below. Expect about 20 minutes of hands-on work; the
training then runs on its own for a day or more.

## What we are testing

Our tile model (`tile_train.py`) has five design choices. Each **ablation** trains the full model with exactly one
of them changed, to measure what that choice is worth. The **baseline** changes all five at once (the simplest
version of the model). Every variant is trained with **3 seeds (0, 1, 2)**, all other settings identical to the full
model. The full model itself is already trained; do not retrain it.

| Variant name (use exactly) | What changes compared with the full model | `tile_train.py` flags |
|---|---|---|
| `a1_no_message_passing` | no message passing between nodes (0 GraphSAGE layers instead of 3) | `--layers 0` |
| `a2_late_join` | config features added after pooling the graph, instead of joined onto every node first | `--join late` |
| `a3_mse_loss` | trained to predict runtime (MSE) instead of to rank (ListMLE) | `--loss mse` |
| `a4_no_node_features` | nodes get only their opcode embedding, not the 140 node features | `--no-node-feat` |
| `a5_undirected` | one mean over all neighbours, instead of separate means over inputs and outputs | `--undirected` |
| `baseline_minimal` | all five changes above together | all five flags |

6 variants × 3 seeds = **18 training runs**. You never type the flags: the job script maps each variant name to them.

### Who runs what

Phuc fills this in. Each person runs their variants one after another in a single chain of jobs.

| Person | Variants (the `QUEUE` value for step 5) |
|---|---|
| | `a1_no_message_passing:a2_late_join` |
| | `a3_mse_loss:a4_no_node_features` |
| | `a5_undirected:baseline_minimal` |

## TC1 rules that matter here

- **Never run Python on the head node** (the machine you SSH into). Installing packages (step 2) is fine; everything
  that runs code goes through `sbatch`. TC1 admins kill such processes and may ban the account.
- Your QoS allows **1 GPU, at most 2 jobs at a time, 6 hours per job**. A training run takes longer than 6 hours, so
  the job script stops each run safely before the limit and resubmits itself to continue. That needs a free job slot:
  **while your chain runs, do not submit any other jobs.**
- Off campus, connect to the NTU VPN first. Log in with `ssh <your NTU id in lower case>@10.96.189.11`.

## Step 1: get the code (head node)

```bash
cd ~
git clone -b main https://github.com/han-676/SC4000.git
cd SC4000
ls ablation    # must list: prepare_job.sh  requirements.txt  setup_env.sh  summary.py  train_job.sh
mkdir -p logs
```
All later commands are run from this `~/SC4000` folder. If `tile_ablation/` is missing, update your clean `main` checkout with `git pull --ff-only origin main`.

## Step 2: Python environment (head node, once, 5-15 min)

```bash
conda deactivate 2>/dev/null   # if your prompt shows (base)
bash tile_ablation/setup_env.sh
```
It builds a virtual environment in `.venv` from TC1's `python/3.12` module, with the same package versions that
trained the full model (torch 2.14.1+cu126, numpy 2.5.4, pandas 3.1.0, scipy 1.18.1). It ends with the four
versions and `setup done`. It only installs packages; step 4 tests them on a GPU.

If it says `module python/3.12 not found`, run `module avail python` and rerun with a 3.12 or newer module,
e.g. `PY_MODULE=python/3.13 bash tile_ablation/setup_env.sh`.

## Step 3: prepare the data (one job, ~10-60 min)

The scripts look for the raw npz files under `~/SC4000/data` by default (any folder below it containing `npz/`,
e.g. `data/npz_all/npz/tile/xla/train`). If yours are somewhere else, tell the scripts **permanently**, because
the training jobs need it too:
```bash
echo 'export SC4000_DATA=/path/to/a/folder/with/your/npz/folder/somewhere/inside' >> ~/.bashrc
source ~/.bashrc
```
Then build the processed tile files (they go to `$SC4000_DATA/processed/`, about 300 MB):
```bash
sbatch tile_ablation/prepare_job.sh
squeue -u $USER                       # wait until the job is gone from the list
tail -3 logs/tile_prep_*.out
```
The log must end with `PREPARE DONE`, and the line before it must be **exactly**:
```
FINGERPRINT node_keep=101/7715.0000 node_mean=101/37.7642 cfg_keep=21/230.0000 cfg_mean=21/25.2865 train=5709 valid=676 test=844
```
If any number differs, your raw data or code differs from everyone else's: stop and send Phuc the log.

## Step 4: check job (~10 min)

```bash
sbatch --export=ALL,STAGE=check tile_ablation/train_job.sh
# when it has finished:
grep -E "CUDA available|LEARNS|WARNING|speed|CHECK" logs/tile_abl_*.out
```
You need `CUDA available: True`, `LEARNS`, `CHECK OK` and `CHECK JOB OK`. The `[4] speed` line estimates how long
one full-model run takes; most ablations are faster (`a1` and `baseline_minimal` much faster).

## Step 5: start your chain (one command)

Use the `QUEUE` value from the table above, for example:
```bash
sbatch --export=ALL,QUEUE=a1_no_message_passing:a2_late_join tile_ablation/train_job.sh
```
This trains seeds 0, 1, 2 of the first variant, then seeds 0, 1, 2 of the second, resubmitting itself as needed.
You can log out; it keeps going.

## Step 6: check on it now and then

```bash
squeue -u $USER                                         # R = running, PD = waiting for a GPU (normal)
grep -hE "^===|valid top5|exit code|ALL DONE|FAILED|RESUBMIT|WARNING" logs/tile_abl_*.out | tail -20
```
What you should see: a `=== <variant> seed N` line per job, a `valid top5 ... tau ...` line every 2 epochs, and
`exit code 3` when a job stops for the time limit (the next job prints `RESUMING`). Each finished run writes
`out/tile_ablations/<variant>/done_seedN.json`. The chain is finished when a log says `ALL DONE`.

If a job failed or the chain stopped, fix the cause (see below) and **submit the same step 5 command again**:
finished seeds are skipped and an interrupted run resumes from its last epoch.

## Step 7: send the results back

When your chain says `ALL DONE`, check that every variant has 3 `done_seed*.json` files:
```bash
ls out/tile_ablations/*/done_seed*.json
```
Then download the folders `~/SC4000/out/tile_ablations/<variant>/` with WinSCP and send them to Phuc (zip them).
You may leave out the `state_seed*.pt` files (resume checkpoints, not needed). Needed per seed:
`done_seedN.json`, `valid_seedN.csv`, `history_seedN.csv`, `model_seedN.pt`.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `syntax error: unexpected end of file` (or `$'\r': command not found`) | The scripts got Windows line endings (copied from a Windows PC). Fix: `sed -i 's/\r$//' tile_ablation/*.sh tile_ablation/requirements.txt`, then rerun. Using `git clone` on TC1 avoids this. |
| `bash tile_ablation/setup_env.sh` fails during `pip install` | Rerun it (it resumes); if it fails again, send Phuc the last 30 lines. |
| prepare log: `no npz/ directory under ...` | `SC4000_DATA` is wrong or not set in `~/.bashrc` (step 3). |
| `no processed tile files ... run: prepare.py` in a training log | Step 3 not done, or `SC4000_DATA` differs between the prepare job and the training jobs. |
| `CUDA available: False` / `torch cannot use the GPU` | Send Phuc the `.out` and `.err` logs of that job. |
| Job stays `PD` with reason `QOSMaxGRESPerUser` or `QOSMaxJobsPerUserLimit` | You have another job running; it starts when that one ends. Do not submit more. |
| Log says `COULD NOT RESUBMIT` | Usually the 2-job limit: once your other job is done, run the `sbatch` command printed in the log. If `logs/tile_abl_<jobid>.err` shows `fetch_config: DNS SRV lookup failed`, your `tile_ablation/train_job.sh` is outdated: `git pull`. |
| Log says `WARNING: SLURM commands do not work inside this job` | The chain will stop after this run. Send Phuc the `.out` and `.err` logs; continue with the printed `sbatch` command meanwhile. |
| Log says `TRAINING FAILED` | Look at the matching `logs/tile_abl_<jobid>.err`; send it to Phuc if unclear. Then resubmit step 5. |

## For Phuc: building the results table

Copy each returned `<variant>` folder into `out/tile_ablations/` on your PC, then:
```bash
uv run tile_ablation/summary.py
```
It reads the full model from `out/tile/` and every variant from `out/tile_ablations/`, and writes
`out/tile_ablations/summary.md` (+ `summary.csv`): top-5 score and Kendall tau (all valid kernels and the no-twin
ones) as mean ± std over seeds, and each variant's per-kernel difference to the full model with a 95% bootstrap
interval. Variants still missing show as `not run yet`. Read both metrics and their paired intervals. Report seed variability separately; a fixed 0.005 cutoff does not establish noise or significance. Current results and the post-hoc checkpoint-window limits are documented in `report/analysis/tile/README.md`.
