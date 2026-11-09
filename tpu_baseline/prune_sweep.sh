#!/bin/bash
#SBATCH --job-name=prune
#SBATCH --time=06:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Pruning-depth test on the BASELINE (layout:nlp:default): keep configurable nodes + 1 / 2 / 3 / 4 / 5 hops of neighbours.
# Every setting = full 5-fold CV x 50 epochs (default model: lr 1e-3, width 256, depth 2, 64 configs/step)
#   -> out_pr_hops<h>/   (score, peak GPU memory, s/epoch, hours per fold, data-loading time, nodes per graph)
#   sbatch prune_sweep.sh                      # hops 1 2 3 4 5
#   PR_HOPS="3 4 5" sbatch prune_sweep.sh      # only some
# Finished settings are skipped; if the job nears 6 h it resubmits itself and continues.
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
PR_HOPS=${PR_HOPS:-"1 2 3 4 5"}; PR_EPOCHS=${PR_EPOCHS:-50}
T0=$(date +%s)
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | hops: $PR_HOPS | epochs $PR_EPOCHS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for h in $PR_HOPS; do
  name="pr_hops$h"
  if [ -f "out_${name}/submission_folds.csv" ]; then echo "=== $name: already finished - skipped"; continue; fi
  left=$(python -c "print(round(5.5 - ($(date +%s) - $T0) / 3600, 2))")
  echo "=== $name: pruning $h hops | ${left} h left in this job"
  python baseline.py --stage cv --hours "$left" --set RUN_NAME="$name" PRUNE_HOPS="$h" EPOCHS="$PR_EPOCHS"
  code=$?
  if [ $code -eq 3 ]; then echo "job time nearly used - resubmitting to continue"; sbatch --export=ALL prune_sweep.sh; exit 0; fi
  if [ $code -ne 0 ]; then echo "setting $name FAILED (exit $code) - stopping"; exit $code; fi
done
echo "=== sweep finished"
python baseline.py --stage cv_report --set REPORT_PREFIX=pr_ REPORT_REF=pr_hops1
