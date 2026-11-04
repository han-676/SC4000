#!/bin/bash
# Quick check, output live in your PuTTY terminal (~10-15 min on a GPU node).
#   bash quick_check.sh                                   # default baseline
#   EXTRA="--set N_LAYERS=4 HIDDEN=512" bash quick_check.sh   # check memory/speed of a bigger setting
srun --partition=UGGPU-TC1 --qos=normal --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 --pty \
     bash -c "source ~/tpu_nlp/activate_env.sh && cd ~/tpu_baseline && python baseline.py --stage check $EXTRA"
