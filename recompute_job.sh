#!/bin/bash
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=tile_recompute
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Recompute the tile predictions on the V100 and compare them with out/tile/tile_predictions.csv.
# Submit from the repo folder (mkdir -p logs first):
#   sbatch recompute_job.sh
# Needs out/tile/model_seed*.pt, out/tile/tile_predictions.csv and data/processed (or SC4000_DATA).
# Writes out/tile/predict_recomputed_cuda.{txt,csv} and _preds.csv; the saved predictions are only read.
# Extra arguments go through EXTRA, e.g. --export=ALL,EXTRA="--repeats 3"
cd "$SLURM_SUBMIT_DIR"
module load anaconda
if ! source activate sc4000 2>/dev/null; then  # the env of tile_job.sh, which produced the saved predictions
    [ -f .venv/py_module.txt ] || { echo "no sc4000 env and no .venv: run bash ablation/setup_env.sh first"; exit 1; }
    module load "$(cat .venv/py_module.txt)"
    source .venv/bin/activate
fi
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date) | python $(which python) | extra: $EXTRA"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python recompute_predictions.py --device cuda $EXTRA
