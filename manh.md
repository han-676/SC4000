Guide for running the xla jobs on TC1

You’ll run two training jobs, one for layout:xla:random and one for layout:xla:default. Each trains a model and writes a Kaggle prediction file. Total time is roughly 3–5 hours of GPU time, mostly unattended.

0. What you need
TC1 access with PuTTY (terminal) and WinSCP (file transfer).
The two zips: tpu_xla_random.zip and tpu_xla_default.zip.
The competition data (Kaggle → “Google – Fast or Slow? Predict AI Model Runtime” → Data). You need the folders npz_all/npz/layout/xla/random and npz_all/npz/layout/xla/default, plus sample_submission.csv.
1. Upload (WinSCP)
Unzip both zips on your laptop.
Drag the folders tpu_xla_random and tpu_xla_default into your TC1 home folder.
In ~/tpu_xla_random/data/, create the folders npz → layout → xla (right-click → New → Directory). Drag your local .../npz/layout/xla/random folder into it.
Do the same for ~/tpu_xla_default/data/npz/layout/xla/, dragging in .../npz/layout/xla/default.
Copy sample_submission.csv into both ~/tpu_xla_random/data/ and ~/tpu_xla_default/data/.
2. One-time Python environment (PuTTY, on the login node)

The job scripts expect the environment at ~/tpu_nlp/activate_env.sh, so create it there. Paste all of this:

bash
mkdir -p ~/tpu_nlp && cd ~/tpu_nlp
cat > setup_env.sh <<'EOF'
#!/bin/bash
module load anaconda
CUDA_IDX=https://download.pytorch.org/whl/cu126
if CONDA_PKGS_DIRS=/tmp/$USER/conda_pkgs conda create -y -n tpu python=3.10; then
    echo 'module load anaconda; source activate tpu' > ~/tpu_nlp/activate_env.sh
else
    echo ">>> conda failed - using a plain Python venv instead"
    rm -rf ~/.conda/envs/tpu
    python3 -m venv ~/venvs/tpu
    echo 'module load anaconda; source ~/venvs/tpu/bin/activate' > ~/tpu_nlp/activate_env.sh
fi
source ~/tpu_nlp/activate_env.sh
pip install --upgrade pip
pip install torch --index-url $CUDA_IDX
pip install numpy pandas scipy
python -c "import torch, numpy, pandas, scipy; print('torch', torch.__version__, '| cuda', torch.version.cuda); print('ENV OK')"
EOF
bash setup_env.sh
Wait for ENV OK. It can take 10–20 min: the home drive is slow, and installing writes many small files.
Don’t press Ctrl+C, even if a step seems stuck for minutes.
If it stops with an error mentioning .conda/pkgs ... symbolic links, run rm -rf ~/.conda/envs/tpu ~/.conda/pkgs/ncurses*, then bash setup_env.sh again.
3. Check the data and fix line endings
bash
cd ~/tpu_xla_random  && sed -i 's/\r$//' *.sh && ls data/npz/layout/xla/random     # test  train  valid
cd ~/tpu_xla_default && sed -i 's/\r$//' *.sh && ls data/npz/layout/xla/default    # test  train  valid
4. Quick check (~10–15 min each, output in the terminal)
bash
cd ~/tpu_xla_random && bash quick_check.sh

It waits for a GPU, then must end with CHECK OK. Look at three lines:

[2]: if it says WARNING - set LAYOUT_PAD_FIX=False, use the alternative command in step 5.
[4]: must say LEARNS.
[5]: the estimated hours.

Then do the same in ~/tpu_xla_default.

5. Start training (you can run 2 jobs at once)
bash
cd ~/tpu_xla_random  && sbatch full.sh
cd ~/tpu_xla_default && sbatch full.sh

If quick check line [2] showed the warning, use EXTRA="--set LAYOUT_PAD_FIX=False" sbatch full.sh in that folder instead.

You can now close PuTTY. The jobs run on the cluster, and if one needs more than ~5.5 h it resubmits itself and continues.

6. Check progress
bash
squeue -u $USER                                   # PD = waiting, R = running, empty = finished
tail -n 5 ~/tpu_xla_random/logs/xr_full_*.out
tail -n 5 ~/tpu_xla_default/logs/xd_full_*.out

Each job is done when its log ends with PREDICT DONE -> .../out/submission_full.csv. If a job disappears without that line, send the .err file from the same logs/ folder.

7. Send the results back

Download these two files with WinSCP and send them to Manh:

~/tpu_xla_random/out/submission_full.csv → rename it to xla_random_submission.csv
~/tpu_xla_default/out/submission_full.csv → rename it to xla_default_submission.csv

Also send the full ep ... lines from each log (grep "full ep" ~/tpu_xla_/logs/full*.out).

For you, when the files come back: create the folders ~/tpu_xla_random/out/ and ~/tpu_xla_default/out/ on your TC1 account. Upload the files there, named submission_full.csv again. Then run:

bash
source ~/tpu_nlp/activate_env.sh && python ~/tpu_xla_random/merge_all.py

merge_all.py is in either zip; copy that folder to your home first if needed. It merges all finished collections into ~/submission_all.csv for Kaggle.
download.pytorch.org