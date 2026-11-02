#!/bin/bash
# One-time Python environment on TC1 (skip if ~/tpu_nlp/activate_env.sh already exists):  bash setup_env.sh  -> ends with ENV OK
# Uses the python/3.11 module + a venv (conda fails on the NFS home: "Too many levels of symbolic links" in ncurses).
set -e
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load python/3.11
ENV=~/tpu_nlp/venv; mkdir -p ~/tpu_nlp
[ -x "$ENV/bin/python" ] || python3.11 -m venv "$ENV"
source "$ENV/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet torch --index-url https://download.pytorch.org/whl/cu121
pip install --quiet numpy pandas scipy
cat > ~/tpu_nlp/activate_env.sh <<EOS
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load python/3.11
source $ENV/bin/activate
EOS
source ~/tpu_nlp/activate_env.sh
python -c "import torch, numpy, pandas, scipy; print('torch', torch.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| scipy', scipy.__version__)"
echo "ENV OK"
