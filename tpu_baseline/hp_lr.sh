#!/bin/bash
#SBATCH --job-name=hp_lr
#SBATCH --time=06:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Learning-rate sweep: 3 settings x 5 folds x 50 epochs (layout:nlp:default), width/depth/configs fixed.
#   sbatch hp_lr.sh                         (width 256, depth 2, 64 configs/step)
source ./hp_common.sh
sweep hp_lr.sh "1e-3 $HP_W $HP_D $HP_K" "3e-4 $HP_W $HP_D $HP_K" "3e-3 $HP_W $HP_D $HP_K"
