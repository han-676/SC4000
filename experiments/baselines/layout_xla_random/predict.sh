#!/bin/bash
#SBATCH --job-name=xr_predict
#SBATCH --time=01:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Re-create the submission from the finished folds (normally done automatically after the last fold).
python tpu_nlp.py --stage predict $EXTRA
