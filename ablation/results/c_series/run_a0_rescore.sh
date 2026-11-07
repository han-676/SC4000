#!/bin/bash
# Waits for ALL A0 SEEDS DONE in a0_chain.log, then runs the C1/C2 rescores of a0_full one at a time.
# C1: chunk64_tta1. C2: chunk32_tta10, chunk128_tta10. Control: chunk64_tta10 (should reproduce the training-time final).
# Does not package anything. Stops at the first failure.
L=~/frozen_v2/a0_chain.log
cd ~/frozen_v2/tpu_ablation || exit 1
while ! grep -q "ALL A0 SEEDS DONE" "$L"; do
  grep -qE "STOPPED:|SUBMIT FAILED" "$L" && { echo "$(date) NOT RESCORING: A0 chain failed, see $L"; exit 1; }
  if ! tmux has-session -t a0_chain 2>/dev/null; then
    sleep 5; grep -q "ALL A0 SEEDS DONE" "$L" && break
    echo "$(date) NOT RESCORING: a0_chain session is gone without success"; exit 1
  fi
  sleep 120
done
n=$(ls out_a0_full/done_fold*.json 2>/dev/null | wc -l)
[ "$n" -eq 5 ] || { echo "$(date) NOT RESCORING: out_a0_full has $n/5 folds"; exit 1; }
echo "$(date) A0 done, starting rescores"
for s in "64 1" "32 10" "128 10" "64 10"; do set -- $s
  echo "$(date) START chunk$1 tta$2"
  sbatch --wait --export=ALL,VARIANT=a0_full,CHUNK=$1,TTA=$2 rescore.sh; c=$?
  f=out_a0_full/rescore/chunk$1_tta$2.json
  [ $c -eq 0 ] && [ -f "$f" ] || { echo "$(date) RESCORE FAILED chunk$1 tta$2 (exit $c), see logs/ab_rescore_*"; exit 1; }
  echo "$(date) DONE chunk$1 tta$2"
done
echo "$(date) ALL RESCORES DONE"
