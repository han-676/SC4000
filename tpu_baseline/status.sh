#!/bin/bash
# bash status.sh                 -> queue, latest fold + tuning logs, finished folds of out_baseline
# bash status.sh baseline_tuned  -> same for out_baseline_tuned
RUN=${1:-baseline}
cd ~/tpu_baseline
squeue -u $USER -o "%.10i %.12j %.8T %.10M %.10l %R"
for f in $(ls -t logs/hp_*.out logs/bl_cv_*.out logs/bl_fold_*.out logs/bl_tune_*.out 2>/dev/null | head -3); do
  echo "--- $f"; grep -E "^===|EXTRA|CV in one job|ep |FINAL|done in|RESUM|stopping|REFUSED|CV mean|PREDICT|TUNE" "$f" | tail -n 6; done
echo "--- finished folds in out_$RUN:"; ls out_$RUN/done_fold*.json 2>/dev/null || echo none
echo "--- finished tuning runs:"; ls -d out_tune_*/ 2>/dev/null | while read d; do [ -f "$d/tune_result.json" ] && echo "  done   $d" || echo "  running/unfinished $d"; done
