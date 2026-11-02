#!/bin/bash
#SBATCH --job-name=ab_manifest
#SBATCH --time=03:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Person 1, once: sbatch manifest.sh -> evaluation_manifest.npz + fold_manifest.csv (loads all graphs, no GPU)
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
python tpu_nlp.py --stage manifest
