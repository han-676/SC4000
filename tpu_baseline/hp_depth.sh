#!/bin/bash
#SBATCH --job-name=hp_depth
#SBATCH --time=06:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Depth (number of GraphSAGE layers) sweep: 2 / 3 / 4, each 5 folds x 50 epochs. Use the best lr and width:
#   HP_LR=3e-3 HP_W=512 sbatch hp_depth.sh
source ./hp_common.sh
sweep hp_depth.sh "$HP_LR $HP_W 2 $HP_K" "$HP_LR $HP_W 3 $HP_K" "$HP_LR $HP_W 4 $HP_K"
