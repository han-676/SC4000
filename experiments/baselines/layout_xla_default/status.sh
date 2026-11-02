#!/bin/bash
# bash status.sh  -> queue, last lines of every fold log, finished folds
cd ~/tpu_xla_default
squeue -u $USER -o "%.10i %.12j %.8T %.10M %.10l %R"
for f in $(ls -t logs/xd_fold_*.out 2>/dev/null | head -2); do echo "--- $f"; grep -E "ep |FINAL|RESUM|stopping|folds finished|PREDICT" "$f" | tail -n 6; done
echo "--- finished folds:"; ls out/done_fold*.json 2>/dev/null || echo none
[ -f out/submission.csv ] && echo "submission ready: out/submission.csv"
