#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# One fold of one variant; started by run_variant.sh (job name ab_<VARIANT>_f<FOLD>).
# Exit 3 = job time ran out -> resubmit the same fold (it resumes); exit 0 -> start the next fold of this lane.
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date) | VARIANT $VARIANT fold $FOLD | EXTRA $EXTRA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
FOLD=${FOLD:-0}; K=${K:-5}; STEP=${STEP:-1}
python tpu_nlp.py --stage train --fold "$FOLD" --hours 5.5 $EXTRA
code=$?
echo "exit code $code"
if [ $code -eq 3 ]; then
    echo "fold $FOLD not finished - resubmitting it to continue"
    sbatch --job-name="ab_${VARIANT}_f${FOLD}" --export=ALL,FOLD=$FOLD,K=$K,STEP=$STEP,VARIANT=$VARIANT,EXTRA="$EXTRA" train_fold.sh
elif [ $code -eq 0 ]; then
    NEXT=$((FOLD + STEP))
    if [ $NEXT -lt $K ]; then
        echo "fold $FOLD done - starting fold $NEXT"
        sbatch --job-name="ab_${VARIANT}_f${NEXT}" --export=ALL,FOLD=$NEXT,K=$K,STEP=$STEP,VARIANT=$VARIANT,EXTRA="$EXTRA" train_fold.sh
    else
        echo "fold $FOLD done - no more folds in this lane"
    fi
fi
