# Shared by hp_lr.sh / hp_width.sh / hp_depth.sh / hp_configs.sh (sourced, not run directly).
# One "setting" = full 5-fold CV of the baseline (layout:nlp:default), 50 epochs, in ONE python run
#   -> out_hp_lr<LR>_w<width>_d<depth>_k<configs per step>/
# Fixed values of the parameters NOT being swept come from HP_LR, HP_W, HP_D, HP_K (defaults = baseline defaults).
cd "$SLURM_SUBMIT_DIR"
source ~/tpu_nlp/activate_env.sh
export PYTHONUNBUFFERED=1
HP_LR=${HP_LR:-1e-3}; HP_W=${HP_W:-256}; HP_D=${HP_D:-2}; HP_K=${HP_K:-64}; HP_EPOCHS=${HP_EPOCHS:-50}
T0=$(date +%s)
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "fixed: lr $HP_LR | width $HP_W | depth $HP_D | configs/step $HP_K | epochs $HP_EPOCHS"

run_setting () {   # usage: run_setting LR WIDTH DEPTH K   -> returns python's exit code (3 = out of time)
  local lr; lr=$(python -c "print(f'{float(\"$1\"):g}')")
  local w=$2 d=$3 k=$4
  local name="hp_lr${lr}_w${w}_d${d}_k${k}"
  if [ -f "out_${name}/submission_folds.csv" ]; then echo "=== $name: already finished - skipped"; return 0; fi
  local left; left=$(python -c "print(round(5.5 - ($(date +%s) - $T0) / 3600, 2))")
  echo "=== $name: lr $lr | width $w | depth $d | configs/step $k | epochs $HP_EPOCHS | ${left} h left in this job"
  python baseline.py --stage cv --hours "$left" --set RUN_NAME="$name" LR="$lr" HIDDEN="$w" N_LAYERS="$d" CONFIGS_PER_GRAPH="$k" EPOCHS="$HP_EPOCHS"
}

sweep () {   # usage: sweep SCRIPT_NAME "LR W D K" "LR W D K" ...
  local script=$1; shift
  for s in "$@"; do
    run_setting $s; code=$?
    if [ $code -eq 3 ]; then echo "job time nearly used - resubmitting $script to continue"; sbatch --export=ALL "$script"; exit 0; fi
    if [ $code -ne 0 ]; then echo "setting '$s' FAILED (exit $code) - stopping this sweep"; exit $code; fi
  done
  echo "=== sweep finished"; python baseline.py --stage cv_report
}
