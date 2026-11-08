#!/bin/bash
# One-time Python environment for the tile ablations on TC1. Run on the head node from the repo folder:
#     bash tile_ablation/setup_env.sh
# Builds a plain venv in .venv (git-ignored) from the TC1 module $PY_MODULE and installs tile_ablation/requirements.txt
# (~3 GB download, 5-15 min). It only installs: no code runs here (TC1 rules forbid running code on the head node);
# the check job (tile_ablation/train_job.sh with STAGE=check) tests the env on a GPU node.
# Not conda: creating conda envs fails on TC1 home folders ("Too many levels of symbolic links" in ncurses).
# Safe to rerun: an existing .venv with torch installed is kept. Other module: PY_MODULE=python/3.13 bash ...
set -euo pipefail
cd "$(dirname "$0")/.."
PY_MODULE=${PY_MODULE:-python/3.12}
VENV=.venv

module purge >/dev/null 2>&1 || true  # drop anaconda etc. from the calling shell, so python3 is the module's
module load "$PY_MODULE" || { echo "module $PY_MODULE not found; pick one from: module avail python"; exit 1; }
# The module may provide only python3.X (plain `python3` can still be the system 3.9 in /usr/bin): ask for python3.X.
PY_VER=${PY_MODULE##*/}; PY_VER=$(echo "$PY_VER" | cut -d. -f1,2)   # python/3.12(.x) -> 3.12
PY=$(command -v "python$PY_VER" || true)
if [ -z "$PY" ] || [ "$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')" != "$PY_VER" ]; then
    echo "module $PY_MODULE gives no python$PY_VER. Found: $(command -v python3 "python$PY_VER" 2>/dev/null | tr '\n' ' ')"
    echo "send this output to Phuc"; exit 1
fi
echo "using $PY: $("$PY" --version)"

if ! "$VENV/bin/python" -c "import sys; assert sys.version_info[:2] == tuple(map(int, '$PY_VER'.split('.')))" \
        2>/dev/null || ! "$VENV/bin/python" -m pip show torch >/dev/null 2>&1; then
    rm -rf "$VENV"  # missing, wrong Python (e.g. an earlier attempt with 3.9) or torch not installed: rebuild
    "$PY" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install --no-cache-dir -r tile_ablation/requirements.txt
fi
echo "$PY_MODULE" > "$VENV/py_module.txt"  # the jobs load the same module before activating the venv
"$VENV/bin/python" -m pip freeze | grep -iE '^(torch|numpy|pandas|scipy)=='
echo "setup done. Next: prepare the data (sbatch tile_ablation/prepare_job.sh), see tile_ablation/README.md"
