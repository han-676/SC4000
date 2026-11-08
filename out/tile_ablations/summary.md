# tile:xla ablations (valid, model-only ranking)

676 valid kernels. top-5 = 2 - best runtime among the 5 predicted configs / best runtime (1 = perfect); tau = Kendall's tau of the full ranking. Each seed is evaluated at the checkpoint it picked (best no-twin top-5). Single-seed top-5 moves by about ±0.003 between epochs, so top-5 differences below ~0.005 are noise; tau is steadier.

## Results (mean ± std over seeds)

| model | change | seeds | params | top-5 | top-5 no-twin | tau | tau no-twin |
|---|---|---|---|---|---|---|---|
| full model | none (3 SAGE layers, early join, ListMLE, node features, directed messages) | 3 | 518,401 | 0.9816 ± 0.0019 | 0.9797 ± 0.0024 | 0.8317 ± 0.0078 | 0.8273 ± 0.0061 |
| A1 no message passing | --layers 0 | 3 | 123,265 | 0.9769 ± 0.0031 | 0.9741 ± 0.0036 | 0.8197 ± 0.0019 | 0.8129 ± 0.0031 |
| A2 late join | --join late | 3 | 501,889 | 0.9773 ± 0.0016 | 0.9743 ± 0.0015 | 0.8141 ± 0.0078 | 0.8072 ± 0.0068 |
| A3 MSE loss | --loss mse | 3 |  | 0.9779 ± 0.0023 | 0.9748 ± 0.0030 | 0.8239 ± 0.0018 | 0.8164 ± 0.0006 |
| A4 no node features | --no-node-feat | 3 |  | 0.9730 ± 0.0021 | 0.9698 ± 0.0019 | 0.7793 ± 0.0055 | 0.7714 ± 0.0047 |
| A5 undirected messages | --undirected | 3 | 420,097 | 0.9809 ± 0.0008 | 0.9792 ± 0.0015 | 0.8125 ± 0.0228 | 0.8096 ± 0.0203 |
| baseline (all five) | --layers 0 --join late --loss mse --no-node-feat --undirected | 3 | 93,825 | 0.9524 ± 0.0041 | 0.9486 ± 0.0033 | 0.6566 ± 0.0466 | 0.6510 ± 0.0461 |

## Difference to the full model (per kernel, seed-averaged; 95% bootstrap interval over kernels)

| model | Δ top-5 | Δ top-5 no-twin | Δ tau | Δ tau no-twin |
|---|---|---|---|---|
| A1 no message passing | -0.0047 [-0.0085, -0.0005] | -0.0055 [-0.0101, -0.0001] | -0.0120 [-0.0146, -0.0093] | -0.0144 [-0.0175, -0.0115] |
| A2 late join | -0.0043 [-0.0074, -0.0013] | -0.0054 [-0.0090, -0.0018] | -0.0176 [-0.0207, -0.0145] | -0.0201 [-0.0237, -0.0167] |
| A3 MSE loss | -0.0037 [-0.0072, +0.0000] | -0.0049 [-0.0092, -0.0002] | -0.0078 [-0.0111, -0.0046] | -0.0109 [-0.0147, -0.0074] |
| A4 no node features | -0.0086 [-0.0131, -0.0037] | -0.0098 [-0.0152, -0.0038] | -0.0524 [-0.0577, -0.0471] | -0.0560 [-0.0620, -0.0500] |
| A5 undirected messages | -0.0006 [-0.0030, +0.0017] | -0.0005 [-0.0033, +0.0025] | -0.0192 [-0.0221, -0.0165] | -0.0177 [-0.0209, -0.0148] |
| baseline (all five) | -0.0292 [-0.0356, -0.0229] | -0.0311 [-0.0389, -0.0235] | -0.1751 [-0.1835, -0.1665] | -0.1763 [-0.1863, -0.1668] |
