#!/bin/bash
#SBATCH --job-name=ab_recheck_f3c32
#SBATCH --time=01:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# One-off reproducibility check of job 72753, fold 3 only: same settings as rescore.sh, isolated copy of the frozen source.
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | recheck a0_full fold 3 chunk 32 tta 10"
nvidia-smi --query-gpu=name,driver_version,ecc.errors.uncorrected.volatile.total --format=csv 2>&1
python tpu_nlp.py --stage rescore --folds 3 --set VARIANT=a0_full EVAL_CHUNK=32 FINAL_TTA=10
