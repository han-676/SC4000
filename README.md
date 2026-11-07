# SC4000 project: Google - Fast or Slow? Predict AI Model Runtime

Kaggle: https://www.kaggle.com/competitions/predict-ai-model-runtime (data: TpuGraphs,
https://github.com/google-research-datasets/tpu_graphs). Private repo: the course rules say not to release the code publicly.
TPUGraph Paper: https://arxiv.org/pdf/2308.13490
## Task in one paragraph
Each sample is an XLA computation graph (nodes = ops with 140 features + an opcode, edges = data flow)
plus many compiler configurations with measured TPU runtimes. For every test graph we output the
configurations ranked fastest-first. There are 5 scored collections:

| collection | config type | what we submit | metric |
|---|---|---|---|
| `tile:xla` | one 24-dim vector per config (`config_feat`) | top 5 configs | top-5 slowdown |
| `layout:{xla,nlp}:{random,default}` | 18-dim vector per configurable node (`node_config_feat`, shape configs × config-nodes × 18) | full ranking | Kendall's tau |

Leaderboard score = mean of the 5 collection scores. See `metrics.py` (verify against the Evaluation tab).

## Setup
```bash
uv sync
# Kaggle token: kaggle.com -> Settings -> API -> Create New Token, then save the KGAT_... string to
# ~/.kaggle/access_token (or set KAGGLE_API_TOKEN). Accept the competition's Rules tab first, or the download gets 403.
export SC4000_DATA=/path/with/space    # default ./data ; needs ~8 GB (6.9 GB raw + 0.8 GB processed)
uv run download.py                     # ~7 GB download, zip deleted after unzipping
uv run prepare.py                      # ~1 h; builds $SC4000_DATA/processed/ (safe to rerun, skips finished files)
```
`prepare.py` reads the large arrays in chunks, so it runs in ~1.5 GB of free RAM.
If local disk is short, run on a Kaggle notebook (data is mounted at `/kaggle/input/predict-ai-model-runtime`,
set `SC4000_DATA` to that) or a lab server.

## Files
- `common.py`: paths, collection/split listing, loading (lazy per key), runtime target
- `metrics.py`: tile top-5 slowdown, layout Kendall tau, ID/order helpers
- `download.py`: Kaggle download + unzip with disk-space check
- `eda.py`: per-graph stats, duplicate configs/noise, leakage checks, opcode shift, constant features → `eda_out/`
  (findings written up in `DATA_FINDINGS.md`)
- `prepare.py`: raw npz → model-ready files in `$SC4000_DATA/processed/` (see its docstring)
- `report/`: LaTeX section on data and preprocessing, its figure and `make_figures.py`
- `tile_train.py`: tile:xla model (early-join GraphSAGE + ListMLE, as in the TpuGraphs paper) with stages
  `check`, `baselines`, `train --seed N` (resumable) and `predict` (seed ensemble + twin lookup, patches the tile rows
  of a submission CSV); outputs in `out/tile/`
- `tile_job.sh`: SLURM job for `tile_train.py` on the TC1 GPU cluster (usage in its header)
- `ablation/` + `ABLATIONS.md`: tile ablation study on TC1 (env setup, data prep and training jobs, `summary.py`
  for the results table); outputs in `out/tile_ablations/<variant>/`

## Tile model
```bash
uv run prepare.py --collections tile:xla     # processed tile files (if not done yet)
uv run tile_train.py --stage check           # few-minute end-to-end test (CPU ok)
uv run tile_train.py --stage baselines       # floors on valid
uv run tile_train.py --stage train --seed 0  # GPU recommended; repeat for seeds 1, 2
uv run tile_train.py --stage predict --base-submission data/sample_submission.csv
```
Ablations (full model with one component changed, plus a minimal baseline with all five changes): flags
`--layers 0`, `--join late`, `--loss mse`, `--no-node-feat`, `--undirected`, and `--name <variant>` for a separate
output folder. How to run them on TC1: [ABLATIONS.md](ABLATIONS.md).

Config 0 of every tile kernel is the compiler's default (its runtime is the normaliser): submitting configs 0-4
already scores ~0.976 on valid, so that is the bar to beat. `predict --hedge-default` always keeps config 0 in slot 5.

## Using the processed data
```python
from common import load_processed
for g in load_processed("layout:nlp:default", "train"):
    g["node_feat"]          # (nodes, kept cols) float32, log-scaled + standardised
    g["node_opcode"]        # (nodes,) uint8, 0..119 -> use an embedding
    g["edge_index"]         # (edges, 2) int32, as in the raw data
    g["node_config_ids"]    # [layout] (config nodes,) which nodes have a layout config
    g["node_config_feat"]   # [layout] (configs, config nodes, 18) int8 in -1..5
    g["config_feat"]        # [tile] (configs, kept cols) float32; raw values in config_feat_raw
    g["config_runtime"]     # (configs,) target; tile = runtime / normaliser
    g["config_idx"]         # (configs,) index in the raw file -> submission indices for test
    g["twin_runtime"]       # [tile valid/test] runtime on an identical train kernel, NaN if none
    g["has_twin"]           # [tile valid/test] True if such a kernel exists
```
- Train: duplicate configs merged (mean runtime); layout capped at 10k configs per graph. Resample ~1,000 per
  graph each epoch: the largest graph is ~580 MB in memory with all 10k.
- Valid layout: 1,000 random configs per graph, like test. Test: every config, in original order.
- Tile score: report it on all valid kernels and on the 544 without a train twin (`has_twin == False`).

## Validation 
The competition ships fixed `train/valid/test` splits per collection. Proposal: train on `train`, report
local scores on `valid` with `metrics.py`, never tune on test. Check `eda_out/leakage_and_notes.txt`
for graphs shared between splits / between random and default searches before trusting `valid`.
