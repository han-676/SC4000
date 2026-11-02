#!/bin/bash
# bash run_variant.sh <VARIANT> [LANES]
# 1) --stage prepare writes / validates out_<VARIANT>/experiment.json (stops here if it fails)
# 2) submits the fold chain(s). TC1 QoS normal allows 1 running GPU job and 2 submitted jobs per user, so the
#    default is ONE lane 0->1->2->3->4 (a finishing job submits its successor; 2 lanes would hit the submit limit).
#    LANES=2 gives folds 0->2->4 and 1->3, only for an account that allows more submitted jobs.
V=${1:?usage: bash run_variant.sh <VARIANT> [LANES]}; LANES=${2:-1}
cd "$(dirname "$0")" && mkdir -p logs
source ~/tpu_nlp/activate_env.sh
python tpu_nlp.py --stage prepare --set VARIANT="$V" || { echo "prepare FAILED - nothing submitted"; exit 1; }
for F in $(seq 0 $((LANES - 1))); do
    sbatch --job-name="ab_${V}_f${F}" --export=ALL,FOLD=$F,K=5,STEP=$LANES,VARIANT=$V,EXTRA="--set VARIANT=$V" train_fold.sh
done
squeue -u "$USER" -o "%.10i %.28j %.2t %.10M %R"
