#!/bin/bash
#SBATCH --job-name=xr_full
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
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Final model: all 227 graphs (train + valid), FULL_EPOCHS (100) epochs, then predicts test -> out/submission_full.csv
python tpu_nlp.py --stage full --hours 5.5 $EXTRA
code=$?
echo "exit code $code"
if [ $code -eq 3 ]; then sbatch --export=ALL,EXTRA="$EXTRA" full.sh; fi
