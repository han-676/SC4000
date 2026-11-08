#!/bin/bash
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=tile_abl
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Tile ablation training on TC1 (see tile_ablation/README.md). Submit from the repo folder (mkdir -p logs first):
#   sbatch --export=ALL,STAGE=check tile_ablation/train_job.sh                     ~10 min test of env + data + GPU
#   sbatch --export=ALL,QUEUE=a2_late_join tile_ablation/train_job.sh              one variant, seeds 0,1,2
#   sbatch --export=ALL,QUEUE=a2_late_join:a3_mse_loss tile_ablation/train_job.sh  several variants, one after another
# Optional: SEED=1 (start seed), NSEEDS=3 (seeds 0..NSEEDS-1).
# TC1 QoS: 1 GPU, at most 2 jobs per user, 6 h per job. So one chain trains one run at a time: a run that nears the
# time limit exits 3 and this job resubmits itself to resume it; a finished run submits the next seed / variant.
# Keep only ONE chain per person and submit no other GPU jobs meanwhile, or the resubmission hits the 2-job limit.
# Finished seeds are skipped, so resubmitting the same command after a crash continues where it stopped.
cd "$SLURM_SUBMIT_DIR"
[ -f .venv/py_module.txt ] || { echo "no .venv: run bash tile_ablation/setup_env.sh first"; exit 1; }
SAVED_SLURM_CONF=${SLURM_CONF:-}
module purge >/dev/null 2>&1 || true  # drop modules inherited from the submitting shell (e.g. anaconda)...
module load slurm >/dev/null 2>&1 || true  # ...but purge also drops slurm (SLURM_CONF), which sbatch needs to resubmit
[ -z "${SLURM_CONF:-}" ] && [ -n "$SAVED_SLURM_CONF" ] && export SLURM_CONF=$SAVED_SLURM_CONF
module load "$(cat .venv/py_module.txt)"
source .venv/bin/activate
export PYTHONUNBUFFERED=1

flags_for() {  # variant name -> tile_train.py flags (one change from the full model; baseline = all five)
    case "$1" in
        a1_no_message_passing) echo "--layers 0" ;;
        a2_late_join)          echo "--join late" ;;
        a3_mse_loss)           echo "--loss mse" ;;
        a4_no_node_features)   echo "--no-node-feat" ;;
        a5_undirected)         echo "--undirected" ;;
        baseline_minimal)      echo "--layers 0 --join late --loss mse --no-node-feat --undirected" ;;
        *) return 1 ;;
    esac
}

STAGE=${STAGE:-train}
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | stage $STAGE | queue ${QUEUE:-} | seed ${SEED:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

if [ "$STAGE" = check ]; then
    python tile_train.py --stage check && echo "CHECK JOB OK"
    exit $?
elif [ "$STAGE" != train ]; then
    echo "unknown STAGE=$STAGE (check | train)"; exit 1
fi

[ -n "${QUEUE:-}" ] || { echo "set QUEUE, e.g. --export=ALL,QUEUE=a2_late_join"; exit 1; }
for v in ${QUEUE//:/ }; do flags_for "$v" >/dev/null || { echo "unknown variant '$v' in QUEUE"; exit 1; }; done
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "torch cannot use the GPU: stopping (see tile_ablation/README.md, troubleshooting)"; exit 1; }
squeue -h -j "$SLURM_JOB_ID" >/dev/null 2>&1 \
    || echo "WARNING: SLURM commands do not work inside this job, so it will not be able to resubmit itself"
SEED=${SEED:-0}; NSEEDS=${NSEEDS:-3}
VARIANT=${QUEUE%%:*}
REST=${QUEUE#*:}; [ "$REST" = "$QUEUE" ] && REST=""
FLAGS=$(flags_for "$VARIANT")

echo "=== $VARIANT seed $SEED: tile_train.py $FLAGS"
python tile_train.py --stage train --name "$VARIANT" --seed "$SEED" --hours 5.5 $FLAGS
code=$?
echo "exit code $code"
if [ $code -eq 3 ]; then
    NEXT_QUEUE=$QUEUE; NEXT_SEED=$SEED                       # time limit: resume the same run
elif [ $code -eq 0 ]; then
    if [ $((SEED + 1)) -lt "$NSEEDS" ]; then
        NEXT_QUEUE=$QUEUE; NEXT_SEED=$((SEED + 1))            # next seed of this variant
    elif [ -n "$REST" ]; then
        NEXT_QUEUE=$REST; NEXT_SEED=0                         # next variant
    else
        echo "ALL DONE: $QUEUE"; exit 0
    fi
else
    echo "TRAINING FAILED: chain stopped (resubmit the same command after fixing; finished seeds are skipped)"
    exit $code
fi
sbatch --export=ALL,STAGE=train,QUEUE=$NEXT_QUEUE,SEED=$NEXT_SEED,NSEEDS=$NSEEDS tile_ablation/train_job.sh \
    || echo "COULD NOT RESUBMIT (2-job limit?): run  sbatch --export=ALL,QUEUE=$NEXT_QUEUE,SEED=$NEXT_SEED tile_ablation/train_job.sh"
