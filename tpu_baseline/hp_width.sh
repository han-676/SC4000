#!/bin/bash
#SBATCH --job-name=hp_width
#SBATCH --time=06:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Width (hidden size) sweep: 64 / 128 / 256 / 512, each 5 folds x 50 epochs. Use the best lr from hp_lr:
#   HP_LR=3e-3 sbatch hp_width.sh
source ./hp_common.sh
sweep hp_width.sh "$HP_LR 256 $HP_D $HP_K" "$HP_LR 128 $HP_D $HP_K" "$HP_LR 512 $HP_D $HP_K" "$HP_LR 64 $HP_D $HP_K"
