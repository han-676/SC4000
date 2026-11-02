#!/bin/bash
# bash check_variant.sh <VARIANT>  -> quick check on a GPU node (~10-15 min). Exit 0 only if the check succeeded AND
# the log ends with CHECK OK; otherwise non-zero. The full output is kept in logs/check_<VARIANT>_<time>.log.
# Needs a free job slot (QoS: 2 submitted jobs per user). Works interactively and without a terminal (no --pty then).
set -o pipefail
V=${1:?usage: bash check_variant.sh <VARIANT>}
D=$(cd "$(dirname "$0")" && pwd); mkdir -p "$D/logs"
LOG="$D/logs/check_${V}_$(date +%Y%m%d_%H%M%S).log"
source ~/tpu_nlp/activate_env.sh || { echo "CHECK FAILED: cannot activate ~/tpu_nlp/activate_env.sh"; exit 1; }
{ python "$D/env_check.py" && CUDA_VISIBLE_DEVICES= python "$D/tpu_nlp.py" --stage identity --set VARIANT="$V"; } 2>&1 | tee "$LOG" \
    || { echo "CHECK FAILED: environment or identity (VARIANT=$V) rejected before any GPU job; log $LOG"; exit 1; }
PTY=""; [ -t 0 ] && [ -t 1 ] && PTY="--pty"
srun --partition=UGGPU-TC1 --qos=normal --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 $PTY \
     bash -c "source ~/tpu_nlp/activate_env.sh && cd $D && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && python tpu_nlp.py --stage check --set VARIANT=$V" \
     2>&1 | tee -a "$LOG"
code=$?
[ $code -ne 0 ] && { echo "CHECK FAILED: srun/python exited with code $code; log $LOG"; exit $code; }
last=$(tr -d '\r' < "$LOG" | grep -v '^[[:space:]]*$' | tail -n 1)
[ "$last" = "CHECK OK" ] || { echo "CHECK FAILED: log does not end with CHECK OK (last line: '$last'); log $LOG"; exit 1; }
echo "check_variant.sh $V: CHECK OK -> $LOG"
