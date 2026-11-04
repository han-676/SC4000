#!/bin/bash
#SBATCH --job-name=bl_cv
#SBATCH --time=06:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# 5-fold CV of the baseline in ONE job: data loaded once, folds 0 -> 4, 100 epochs each, then CV table + submission.
#   sbatch run_cv.sh                         -> out_baseline_e100/
# Other settings (never put a comma inside EXTRA):
#   EXTRA="--set RUN_NAME=baseline_tuned EPOCHS=100 LR=3e-4 N_LAYERS=3 HIDDEN=128" sbatch run_cv.sh
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
EXTRA=${EXTRA:-"--set RUN_NAME=baseline_e100 EPOCHS=100"}
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | EXTRA: $EXTRA"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python baseline.py --stage cv --hours 5.5 $EXTRA
code=$?
echo "exit code $code"
if [ $code -eq 3 ]; then echo "time limit near - resubmitting to continue"; sbatch --export=ALL,EXTRA="$EXTRA" run_cv.sh; fi
