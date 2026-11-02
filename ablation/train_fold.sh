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
# Python exit 0 -> submit the next fold of this lane (or finish the lane); exit 3 -> resubmit the same fold (it resumes);
# any other exit -> FAILED, this job exits with that code and submits nothing. A failed sbatch also fails the job.
cd "$SLURM_SUBMIT_DIR" || exit 1
source ~/tpu_nlp/activate_env.sh || { echo "FAILED: cannot activate ~/tpu_nlp/activate_env.sh"; exit 1; }
export PYTHONUNBUFFERED=1
FOLD=${FOLD:-0}; K=${K:-5}; STEP=${STEP:-1}
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date) | VARIANT $VARIANT fold $FOLD | EXTRA $EXTRA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

submit() {   # submit <fold>: sbatch the fold, exit non-zero if the submission is rejected
    local out
    if ! out=$(sbatch --job-name="ab_${VARIANT}_f$1" --export=ALL,FOLD=$1,K=$K,STEP=$STEP,VARIANT=$VARIANT,EXTRA="$EXTRA" train_fold.sh 2>&1); then
        echo "FAILED: sbatch for fold $1 was rejected: $out"; exit 4
    fi
    echo "$out"
}

python tpu_nlp.py --stage train --fold "$FOLD" --hours 5.5 $EXTRA
code=$?
echo "exit code $code"
case $code in
    3)  echo "fold $FOLD not finished - resubmitting it to continue"; submit "$FOLD" ;;
    0)  NEXT=$((FOLD + STEP))
        if [ $NEXT -lt "$K" ]; then echo "fold $FOLD done - starting fold $NEXT"; submit "$NEXT"
        else echo "fold $FOLD done - no more folds in this lane"; fi ;;
    *)  echo "FAILED: training of fold $FOLD exited with code $code - no successor submitted (see logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.err)"
        exit $code ;;
esac
exit 0
