#!/bin/bash
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --job-name=tile_prep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Builds the processed tile files from the raw npz files you already have (no GPU, no download).
# Submit from the repo folder:   mkdir -p logs && sbatch tile_ablation/prepare_job.sh
# The raw data must be under $SC4000_DATA (default: ./data), anywhere below it in an npz/ folder
# (e.g. data/npz_all/npz/tile/xla/{train,valid,test}). If yours is elsewhere: export SC4000_DATA=/path before sbatch.
# Writes $SC4000_DATA/processed/tile/xla/... and processed/stats_tile.npz, then prints a fingerprint to compare with
# the expected values in tile_ablation/README.md (so everyone trains on identical data).
cd "$SLURM_SUBMIT_DIR"
[ -f .venv/py_module.txt ] || { echo "no .venv: run bash tile_ablation/setup_env.sh first"; exit 1; }
module purge >/dev/null 2>&1 || true
module load "$(cat .venv/py_module.txt)"
source .venv/bin/activate
export PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname) at $(date)"
python -c "from common import DATA_DIR, npz_root; print('data dir', DATA_DIR, '| raw npz at', npz_root())" || exit 1
python prepare.py --collections tile:xla || exit $?
python - <<'EOF'
import glob
import numpy as np
from common import PROCESSED_DIR as P
st = np.load(P / "stats_tile.npz")
print("FINGERPRINT", " ".join(f"{k}={len(st[k])}/{float(np.asarray(st[k], dtype=np.float64).sum()):.4f}"
                              for k in ("node_keep", "node_mean", "cfg_keep", "cfg_mean")),
      " ".join(f"{s}={len(glob.glob(str(P / 'tile' / 'xla' / s / '*.npz')))}" for s in ("train", "valid", "test")))
EOF
echo "PREPARE DONE"
