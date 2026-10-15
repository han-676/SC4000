# SC4000 project: Google - Fast or Slow? Predict AI Model Runtime

Kaggle: https://www.kaggle.com/competitions/predict-ai-model-runtime (data: TpuGraphs,
https://github.com/google-research-datasets/tpu_graphs). Private repo: the course rules say not to release the code publicly.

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
# Kaggle token: kaggle.com -> Settings -> API -> Create New Token -> save to ~/.kaggle/kaggle.json
# and click "I understand and accept" on the competition's Rules tab first.
export SC4000_DATA=/path/with/space    # default ./data ; the dataset is large
uv run download.py
```
If local disk is short, run on a Kaggle notebook (data is mounted at `/kaggle/input/predict-ai-model-runtime`,
set `SC4000_DATA` to that) or a lab server.

## Files
- `common.py`: paths, collection/split listing, loading (lazy per key), runtime target
- `metrics.py`: tile top-5 slowdown, layout Kendall tau, ID/order helpers
- `download.py`: Kaggle download + unzip with disk-space check
- `eda.py`: per-graph stats, duplicate configs/noise, leakage checks, opcode shift, constant features → `eda_out/`

## Validation (to agree with Phuc)
The competition ships fixed `train/valid/test` splits per collection. Proposal: train on `train`, report
local scores on `valid` with `metrics.py`, never tune on test. Check `eda_out/leakage_and_notes.txt`
for graphs shared between splits / between random and default searches before trusting `valid`.
