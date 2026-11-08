#!/bin/bash
# bash run_variant.sh <VARIANT> [LANES]
# 1) environment check + --stage prepare writes / validates out_<VARIANT>/experiment.json (stops here if either fails)
# 2) submits the fold chain(s). TC1 QoS normal allows 1 running GPU job and 2 submitted jobs per user, so the
#    default is ONE lane 0->1->2->3->4 (a finishing job submits its successor; 2 lanes would hit the submit limit).
#    LANES=2 gives folds 0->2->4 and 1->3, only for an account that allows more submitted jobs.
# Exits non-zero, naming the lane, if any submission is rejected.
V=${1:?usage: bash run_variant.sh <VARIANT> [LANES]}; LANES=${2:-1}
case $LANES in 1|2) ;; *) echo "FAILED: LANES must be 1 or 2 (got '$LANES')"; exit 2 ;; esac
cd "$(dirname "$0")" && mkdir -p logs || exit 1
source ~/tpu_nlp/activate_env.sh || { echo "FAILED: cannot activate ~/tpu_nlp/activate_env.sh"; exit 1; }
python env_check.py || { echo "FAILED: environment differs from env_lock.txt - nothing submitted"; exit 1; }
python tpu_nlp.py --stage prepare --set VARIANT="$V" || { echo "FAILED: prepare - nothing submitted"; exit 1; }
n=0
for F in $(seq 0 $((LANES - 1))); do
    if ! out=$(sbatch --job-name="ab_${V}_f${F}" --export=ALL,FOLD=$F,K=5,STEP=$LANES,VARIANT=$V,EXTRA="--set VARIANT=$V" train_fold.sh 2>&1); then
        echo "FAILED: lane starting at fold $F was NOT submitted: $out"; exit 3
    fi
    echo "lane fold $F -> $out (job name ab_${V}_f${F})"; n=$((n + 1))
done
[ $n -ge 1 ] || { echo "FAILED: no job submitted"; exit 3; }
squeue -u "$USER" -o "%.10i %.28j %.2t %.10M %R" || true
