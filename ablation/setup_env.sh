#!/bin/bash
# Python environment on TC1:  bash setup_env.sh  -> ends with ENV OK (exact versions of env_lock.txt) or fails.
# Safe to rerun: an existing ~/tpu_nlp/venv is brought to the locked versions and verified, never trusted blindly.
# Uses the python/3.11 module + a venv (conda fails on the NFS home: "Too many levels of symbolic links" in ncurses).
set -e
D=$(cd "$(dirname "$0")" && pwd)
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load python/3.11
ENV=~/tpu_nlp/venv; mkdir -p ~/tpu_nlp
[ -x "$ENV/bin/python" ] || python3.11 -m venv "$ENV"
source "$ENV/bin/activate"
pip install --quiet -r "$D/env_lock.txt" --extra-index-url https://download.pytorch.org/whl/cu121
cat > ~/tpu_nlp/activate_env.sh <<EOS
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load python/3.11
source $ENV/bin/activate
EOS
source ~/tpu_nlp/activate_env.sh
python "$D/env_check.py"
