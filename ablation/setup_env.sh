#!/bin/bash
# Python environment on TC1:  bash setup_env.sh  -> ends with ENV OK (exact versions of env_lock.txt) or fails.
# env_lock.txt = the historical environment of the 0.558 nlp:default run (torch 2.14.1+cu126).
# - ~/tpu_nlp/activate_env.sh exists: it is verified against env_lock.txt and reused; on a mismatch this script stops
#   and does NOT overwrite it (move it aside yourself if you want a fresh environment).
# - it does not exist: builds ~/tpu_nlp/venv_hist on the python/3.11 module and writes activate_env.sh.
# (conda fails on the NFS home: "Too many levels of symbolic links" in ncurses, hence a venv.)
D=$(cd "$(dirname "$0")" && pwd)
A=~/tpu_nlp/activate_env.sh
if [ -f "$A" ]; then
    source "$A" || { echo "ENV FAILED: cannot source $A"; exit 1; }
    if python "$D/env_check.py"; then echo "(reused the existing $A)"; exit 0; fi
    echo "ENV FAILED: the existing $A points to a different environment. It was NOT overwritten."
    echo "  To build the locked one: mv $A $A.old && bash setup_env.sh"
    exit 1
fi
set -e
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load python/3.11
ENV=~/tpu_nlp/venv_hist; mkdir -p ~/tpu_nlp
[ -x "$ENV/bin/python" ] || python3.11 -m venv "$ENV"
source "$ENV/bin/activate"
pip install --quiet -r "$D/env_lock.txt" --extra-index-url https://download.pytorch.org/whl/cu126
cat > "$A" <<EOS
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load python/3.11
source $ENV/bin/activate
EOS
source "$A"
python "$D/env_check.py"
