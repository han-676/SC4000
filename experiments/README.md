# Experiment records

`registry.csv` is the durable index of project experiments. Add one row for every reported run, including failed or
negative results that inform later decisions. Large run artifacts belong under the ignored `outputs/runs/` directory.

For each run, preserve its configuration, Git commit, seed, per-graph validation predictions, aggregate metrics,
runtime, and a short interpretation. This keeps baseline comparisons and ablations reproducible for the report.

Dataset observations from the initial exploration are recorded in `DATA_FINDINGS.md`.

