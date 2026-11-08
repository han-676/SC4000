# Ablation uncertainty used in the report

Generated on 2026-11-09 from `ablation` commit
`be81f61033e3bc147929dad82085eee5ef5c6c9e` using its existing
`ablation/ablation_table.py`, without modifying the analysis method.
Analysis script SHA-256:
`79056d4e224881aeabed0505b78511ca846d3b9a9ff770e03fe5ecfb0d48ca82`.

Inputs: `result_a0_full.zip`, `result_a0_seed1.zip`, `result_a0_seed2.zip`,
`result_a1_no_cross.zip`, `result_a2_no_se.zip`, `result_a4_numeric.zip`,
`result_a5_no_instnorm.zip`, and `result_a6_no_padfix.zip`, under
`ablation/results/` at that commit. Each archive matched the published
`SHA256SUMS`. The analysis also verified archive manifests, source/fold/evaluation
file hashes, matching experiment identities, complete held-out graph sets and
the intended setting differences against A0.

## Method and interpretation

- Paired delta: variant minus A0 on the same 218 held-out graphs.
- Primary intervals: 95% percentile family-cluster bootstrap, 10,000 resamples,
  NumPy `default_rng(0)` reset for each paired comparison. The 42 families are
  sampled with replacement, retaining every graph in each sampled family;
  the statistic is the graph-weighted mean delta in that resample.
- These are marginal intervals conditional on the fitted CV models and training
  seed 42. They do not account for training-seed uncertainty, dependence induced
  by overlapping CV training sets, or multiple comparisons.
- A0 seeds 42, 1 and 2 are summarized descriptively. Their observed mean-score
  range (0.0037551) is not an uncertainty interval or a bound on the seed
  sensitivity of the ablated variants. No repeated ablation seeds are in these
  eight archives.
- `report.md` is the unedited upstream analyzer output. Its automatic
  “candidate clear effect” labels implement the handoff's heuristic; the report
  prose retains the conditional interpretation above. Its C-series section is
  separate inference sensitivity and does not measure component-by-TTA interactions.

## Outputs

- `ablation_summary.csv`: full-precision effects, intervals and secondary statistics.
- `per_graph_delta.csv`: paired graph deltas and family membership.
- `a0_seed_spread.csv`: per-graph results and variation across A0's three seeds.
- `report.md`: complete generated analysis.
- `../../figures/fig_ablation_delta.pdf`: generated from the summary CSV by
  `../../scripts/make_ablation_figure.py`.

## Reproduce

Export the eight result ZIPs and `ablation/ablation_table.py` from the pinned
commit to a separate working directory. With NumPy, pandas and SciPy installed:

```bash
python /path/to/ablation_table.py /path/to/results/result_a*.zip \
    --out report/analysis/ablation
```

Supply only the eight ZIPs listed above. Then, with Matplotlib installed:

```bash
python report/scripts/make_ablation_figure.py
```

Generation environment: Python 3.11, NumPy 2.4.6, pandas 3.1.1, SciPy 1.17.1,
Matplotlib 3.11.2. No retraining was performed and no model settings were changed.
