#!/bin/bash
#SBATCH --job-name=bl_predict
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
# Re-create the CV table + test submission from finished folds (normally automatic after the last fold).
# Use the SAME EXTRA as the training run, e.g.  EXTRA="--set RUN_NAME=baseline_tuned LR=3e-4 ..." sbatch predict.sh
python baseline.py --stage predict $EXTRA
