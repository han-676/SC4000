# Tile ablations a3 & a4 — model checkpoints (.pt)

Owner: manh003 · Collection: tile:xla · 3 seeds (0,1,2) per variant.

## Variants
- `a3_mse_loss/` — trained with `--loss mse`
- `a4_no_node_features/` — trained with `--no-node-feat`
Everything else at `tile_train.py` defaults (100 epochs, best-top5 checkpoint).

## Files (per variant, seed = 0,1,2)
- `model_seed{N}.pt` (~2 MB) — the **trained model weights** at the best epoch (use these to load/evaluate the model).
- `state_seed{N}.pt` (~6 MB) — the **full training state** (model + optimizer + scheduler + epoch), for **resuming** training.

## Loading
Rebuild the model with the matching flags, then load the weights. Roughly:
```python
import torch
# a3: build model as in tile_train.py with --loss mse
# a4: build model with --no-node-feat (node_feat=False)
sd = torch.load("a3_mse_loss/model_seed0.pt", map_location="cpu")
model.load_state_dict(sd)   # if the file is a state_dict
```
Exact construction is in `tile_train.py` (`build_model`) on the `tile` branch. Match the variant's flag so the layer shapes line up (a4's input layer is smaller because it drops the 140 node features).

Final validation results for these checkpoints are in the raw outputs (`done_seed*.json`).
