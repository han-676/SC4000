#!/bin/bash
# bash status.sh <VARIANT>  -> queue, last lines of the variant's fold logs, finished folds
V=${1:?usage: bash status.sh <VARIANT>}
cd "$(dirname "$0")"
squeue -u "$USER" -o "%.10i %.28j %.8T %.10M %.10l %R"
for f in $(ls -t logs/ab_${V}_f*.out 2>/dev/null | head -2); do
    echo "--- $f"; grep -E "ep |FINAL|RESUM|stopping|folds finished|REFUSED|Error|Traceback" "$f" | tail -n 6
done
n=$(ls out_${V}/done_fold*.json 2>/dev/null | wc -l)
echo "--- $V: $n/5 folds done"; ls out_${V}/done_fold*.json 2>/dev/null
