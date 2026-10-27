#!/bin/bash
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=tile
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# tile:xla model on TC1. Submit from the repo folder (mkdir -p logs first):
#   sbatch --export=ALL,STAGE=check tile_job.sh          quick test on the GPU (~5 min)
#   sbatch --export=ALL,NSEEDS=1 tile_job.sh             train seed 0 only, then predict
#   sbatch --export=ALL,SEED=1,NSEEDS=3 tile_job.sh      train seeds 1 and 2 (one after the other), then predict
#   sbatch --export=ALL,STAGE=predict tile_job.sh        predict again from the finished seeds
# Extra arguments go through EXTRA, e.g. --export=ALL,STAGE=predict,EXTRA="--hedge-default"
# A train job that runs out of time exits 3 and resubmits itself; the next job resumes from the last epoch.
cd "$SLURM_SUBMIT_DIR"
module load anaconda
source activate sc4000
export PYTHONUNBUFFERED=1
STAGE=${STAGE:-train}; SEED=${SEED:-0}; NSEEDS=${NSEEDS:-3}
BASE=${BASE:-data/sample_submission.csv}
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | stage $STAGE seed $SEED of $NSEEDS | extra: $EXTRA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$STAGE" = predict ]; then
    python tile_train.py --stage predict --base-submission "$BASE" $EXTRA
    exit $?
elif [ "$STAGE" != train ]; then
    python tile_train.py --stage "$STAGE" $EXTRA
    exit $?
fi

python tile_train.py --stage train --seed "$SEED" --hours 5.5 $EXTRA
code=$?
echo "exit code $code"
if [ $code -eq 3 ]; then
    sbatch --export=ALL,STAGE=train,SEED=$SEED,NSEEDS=$NSEEDS tile_job.sh
elif [ $code -eq 0 ]; then
    NEXT=$((SEED + 1))
    if [ $NEXT -lt "$NSEEDS" ]; then
        sbatch --export=ALL,STAGE=train,SEED=$NEXT,NSEEDS=$NSEEDS tile_job.sh
    else
        python tile_train.py --stage predict --base-submission "$BASE"
    fi
fi
