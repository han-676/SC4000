#!/bin/bash
# 5-fold CV of the baseline: 2 lanes (folds 0 -> 2 -> 4 and 1 -> 3), auto-resume, CV table + test prediction at the end.
#   bash run_all.sh                                                             # L0  = default baseline  -> out_baseline/
#   EXTRA="--set RUN_NAME=baseline_tuned LR=3e-4 N_LAYERS=3 HIDDEN=128" bash run_all.sh   # L0* = tuned baseline -> out_baseline_tuned/
# Never put a comma inside EXTRA.
cd ~/tpu_baseline && mkdir -p logs
sbatch --export=ALL,FOLD=0,K=5,EXTRA="$EXTRA" train_fold.sh
sbatch --export=ALL,FOLD=1,K=5,EXTRA="$EXTRA" train_fold.sh
squeue -u $USER
