#!/bin/bash
# bash check_variant.sh <VARIANT>  -> interactive quick check on a GPU node (~10-15 min), must end with CHECK OK.
# The output is also saved in logs/check_<VARIANT>_<time>.log. Needs a free job slot (QoS: 2 submitted jobs per user).
V=${1:?usage: bash check_variant.sh <VARIANT>}
D=$(cd "$(dirname "$0")" && pwd); mkdir -p "$D/logs"
srun --partition=UGGPU-TC1 --qos=normal --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 --pty \
     bash -c "source ~/tpu_nlp/activate_env.sh && cd $D && python tpu_nlp.py --stage check --set VARIANT=$V" \
     2>&1 | tee "$D/logs/check_${V}_$(date +%Y%m%d_%H%M%S).log"
