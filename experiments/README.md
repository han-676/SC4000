# Experiment records

`registry.csv` is the durable index of project experiments. Add one row for every reported run, including failed or
negative results that inform later decisions. Large run artifacts belong under the ignored `outputs/runs/` directory.

For each run, preserve its configuration, Git commit, seed, per-graph validation predictions, aggregate metrics,
runtime, and a short interpretation. This keeps baseline comparisons and ablations reproducible for the report.

Dataset observations from the initial exploration are recorded in `DATA_FINDINGS.md`.
Completed milestones and numerical results are recorded in `RESULTS.md`.

## TGraph cross-validation analysis

After all five TGraph folds finish, summarize the held-out results with:

```bash
python scripts/analyze_tgraph_cv.py /path/to/tpu_xla_random --label layout:xla:random
python scripts/analyze_tgraph_cv.py /path/to/tpu_xla_default --label layout:xla:default
```

Each run creates `out/analysis/cv_fold_summary.csv`, `cv_graph_scores.csv`, and
`cv_summary.json` inside the collection directory. The graph-level mean is the
primary aggregate; a plain mean of fold scores can be misleading when folds
contain different numbers of graphs.

