#!/bin/bash
#SBATCH --job-name=bl_fold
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
# Usage: sbatch --export=ALL,FOLD=0 train_fold.sh      (normally started by run_all.sh)
FOLD=${FOLD:-0}; K=${K:-5}
python baseline.py --stage train --fold "$FOLD" --hours 5.5 $EXTRA
code=$?
echo "exit code $code"
if [ $code -eq 3 ]; then
    echo "fold $FOLD not finished - resubmitting it to continue"
    sbatch --export=ALL,FOLD=$FOLD,K=$K,EXTRA="$EXTRA" train_fold.sh
elif [ $code -eq 0 ]; then
    NEXT=$((FOLD + 2))
    if [ $NEXT -lt $K ]; then
        echo "fold $FOLD done - starting fold $NEXT"
        sbatch --export=ALL,FOLD=$NEXT,K=$K,EXTRA="$EXTRA" train_fold.sh
    else
        echo "fold $FOLD done - no more folds in this lane"
    fi
fi
