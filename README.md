# SC4000 project: Google - Fast or Slow? Predict AI Model Runtime

Kaggle: https://www.kaggle.com/competitions/predict-ai-model-runtime (data: TpuGraphs,
https://github.com/google-research-datasets/tpu_graphs). Private repo: the course rules say not to release the code publicly.
TpuGraphs paper: https://arxiv.org/pdf/2308.13490

## Task in one paragraph

Each sample is an XLA computation graph (nodes = ops with 140 features + an opcode, edges = data flow)
plus many compiler configurations with measured TPU runtimes. For every test graph we output the
configurations ranked fastest-first. There are 5 scored collections:

| collection | config type | what we submit | metric |
|---|---|---|---|
| `tile:xla` | one 24-dim vector per config (`config_feat`) | top 5 configs | top-5 slowdown |
| `layout:{xla,nlp}:{random,default}` | 18-dim vector per configurable node (`node_config_feat`, shape configs × config-nodes × 18) | full ranking | Kendall's tau |

Leaderboard score = mean of the five collection scores. See `src/sc4000/metrics.py`; its formulas must still be
verified against the competition Evaluation page before final use.

## Setup

```bash
uv sync
# Kaggle token: kaggle.com -> Settings -> API -> Create New Token, then save the KGAT_... string to
# ~/.kaggle/access_token (or set KAGGLE_API_TOKEN). Accept the competition's Rules tab first, or the download gets 403.
export SC4000_DATA=/path/with/space    # default ./data ; needs ~8 GB (6.9 GB raw + 0.8 GB processed)
uv run python scripts/download_data.py # ~7 GB download, zip deleted after unzipping
uv run python scripts/prepare_data.py  # ~1 h; builds processed data; safe to rerun
```
`prepare_data.py` reads large arrays in chunks, so it runs in about 1.5 GB of free RAM.
If local disk is short, run on a Kaggle notebook (data is mounted at `/kaggle/input/predict-ai-model-runtime`,
set `SC4000_DATA` to that) or a lab server.

## Repository layout

- `src/sc4000/`: reusable data, preprocessing, metric, EDA, and download logic.
- `scripts/`: thin command-line entry points.
- `tests/`: fast checks for core data and metric behavior.
- `notebooks/prototypes/`: exploratory notebooks; saved notebook results are not automatically trusted as reproduced.
- `configs/`: versioned settings for reproducible model runs.
- `experiments/`: the experiment registry and durable research findings.
- `report/`: LaTeX sections, references, figures, and figure-generation scripts.
- `data/`: raw and processed data, ignored by Git.
- `outputs/`: generated runs, models, EDA tables, predictions, and submissions, ignored by Git.

Run the fast checks with:

```bash
uv run python -m unittest discover -s tests
```

## Using the processed data

```python
from sc4000.data import load_processed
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
local scores on `valid` with `sc4000.metrics`, never tune on test. Check `outputs/eda/leakage_and_notes.txt`
for graphs shared between splits / between random and default searches before trusting `valid`.
