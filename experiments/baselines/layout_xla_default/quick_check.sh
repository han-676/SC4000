#!/bin/bash
# Quick check, output live in your PuTTY terminal (~10-15 min on a GPU node). Run from ~/tpu_nlp:  bash quick_check.sh
srun --partition=UGGPU-TC1 --qos=normal --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 --pty \
     bash -c 'source ~/tpu_nlp/activate_env.sh && cd ~/tpu_xla_default && python tpu_nlp.py --stage check'
