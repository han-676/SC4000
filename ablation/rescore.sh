#!/bin/bash
#SBATCH --job-name=ab_rescore
#SBATCH --time=03:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# C-series (inference sensitivity), best checkpoints of a finished variant, no retraining:
#   sbatch --export=ALL,VARIANT=a0_full,CHUNK=64,TTA=1 rescore.sh      -> out_a0_full/rescore/chunk64_tta1.json
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | rescore $VARIANT chunk $CHUNK tta $TTA"
python tpu_nlp.py --stage rescore --set VARIANT="$VARIANT" EVAL_CHUNK="$CHUNK" FINAL_TTA="$TTA"
