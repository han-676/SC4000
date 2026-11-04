#!/bin/bash
#SBATCH --job-name=bl_tune
#SBATCH --time=06:00:00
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
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | EXTRA: $EXTRA"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# One tuning run on the inner split. Only LR, N_LAYERS, HIDDEN may be set:
#   EXTRA="--set LR=3e-4" sbatch tune.sh
#   EXTRA="--set LR=1e-3 N_LAYERS=3" sbatch tune.sh
python baseline.py --stage tune --hours 5.5 $EXTRA
code=$?
echo "exit code $code"
if [ $code -eq 3 ]; then sbatch --export=ALL,EXTRA="$EXTRA" tune.sh; fi
