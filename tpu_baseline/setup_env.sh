#!/bin/bash
# Run ONCE per cluster account, on the login node:   bash setup_env.sh
# Creates the Python environment and ~/tpu_nlp/activate_env.sh, which every job script sources.
# If that file already exists and works (e.g. you ran an earlier package), nothing is reinstalled.
mkdir -p ~/tpu_nlp
ACT=~/tpu_nlp/activate_env.sh
if [ -f "$ACT" ] && bash -c "source $ACT && python -c 'import torch, numpy, pandas, scipy'" 2>/dev/null; then
    echo "environment already set up ($ACT)"; bash -c "source $ACT && python -c 'import torch; print(\"torch\", torch.__version__)'"
    echo "ENV OK"; exit 0
fi
export CONDA_PKGS_DIRS=/tmp/$USER/conda_pkgs; mkdir -p "$CONDA_PKGS_DIRS"     # fresh package cache (avoids broken shared caches)
ok=0
if module load anaconda 2>/dev/null; then
    if conda env list | grep -q "^tpu " || conda create -y -n tpu python=3.10; then
        source activate tpu && ok=1 && echo 'module load anaconda 2>/dev/null; source activate tpu' > "$ACT"
    fi
fi
if [ $ok -ne 1 ]; then                                                      # fallback: plain virtual environment
    echo "conda not usable - falling back to a venv in ~/venvs/tpu"
    python3 -m venv ~/venvs/tpu && source ~/venvs/tpu/bin/activate && ok=1 && echo 'source ~/venvs/tpu/bin/activate' > "$ACT"
fi
[ $ok -eq 1 ] || { echo "could not create an environment"; exit 1; }
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126       # pip on a network home drive can take 10+ min
pip install numpy pandas scipy
bash -c "source $ACT && python -c 'import torch, numpy, pandas, scipy; print(\"torch\", torch.__version__, \"| cuda build\", torch.version.cuda)'" && echo "ENV OK"
