#!/bin/bash
#SBATCH --job-name=hp_cfg
#SBATCH --time=06:00:00
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Configs-per-step sweep: 32 / 64 / 128 configs per graph per training step, each 5 folds x 50 epochs.
# Use the best lr, width and depth:   HP_LR=3e-3 HP_W=512 HP_D=3 sbatch hp_configs.sh
source ./hp_common.sh
sweep hp_configs.sh "$HP_LR $HP_W $HP_D 64" "$HP_LR $HP_W $HP_D 32" "$HP_LR $HP_W $HP_D 128"
