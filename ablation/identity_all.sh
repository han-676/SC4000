#!/bin/bash
# bash identity_all.sh  -> CPU identity validation of all 21 presets (login node, ~2 min): preset diff, parameter
# accounting, OUT path; fails unless every preset prints IDENTITY OK with the same four hashes.
cd "$(dirname "$0")" && mkdir -p logs
source ~/tpu_nlp/activate_env.sh
LOG=logs/identity_all_$(date +%Y%m%d_%H%M%S).log; : > "$LOG"
NAMES="a0_full a0_seed1 a0_seed2"
for a in a1_no_cross a2_no_se a3_no_edges a4_numeric a5_no_instnorm a6_no_padfix; do NAMES="$NAMES $a"; done
for a in a1_no_cross a2_no_se a3_no_edges a4_numeric a5_no_instnorm a6_no_padfix; do NAMES="$NAMES ${a}_seed1 ${a}_seed2"; done
fail=0
for v in $NAMES; do
    out=$(CUDA_VISIBLE_DEVICES= python tpu_nlp.py --stage identity --set VARIANT=$v 2>&1); echo "$out" >> "$LOG"
    if echo "$out" | grep -q "IDENTITY OK"; then
        echo "$v: OK | $(echo "$out" | grep 'setting diff') | $(echo "$out" | grep -o 'effective {[^}]*}')"
    else echo "$v: FAILED"; echo "$out" | tail -n 5; fail=1; fi
done
nh=$(grep -E "^  (source|data_manifest|fold|eval)_hash" "$LOG" | sort -u | wc -l)
echo "$(echo $NAMES | wc -w) presets | distinct hash lines across presets: $nh (must be 4)"
[ $fail -eq 0 ] && [ "$nh" -eq 4 ] && echo "IDENTITY ALL OK" || { echo "IDENTITY ALL FAILED"; exit 1; }
