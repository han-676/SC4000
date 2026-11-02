#!/bin/bash
# Starts the 5-fold training as 2 parallel lanes (QoS allows 2 jobs): folds 0 -> 2 -> 4 and folds 1 -> 3.
# Each fold job resubmits itself if 6 h is not enough, then starts the next fold of its lane.
# When the last fold finishes, the same job writes out/submission.csv automatically.
cd ~/tpu_xla_default && mkdir -p logs out
sbatch --export=ALL,FOLD=0,K=5,EXTRA="$EXTRA" train_fold.sh
sbatch --export=ALL,FOLD=1,K=5,EXTRA="$EXTRA" train_fold.sh
squeue -u $USER
