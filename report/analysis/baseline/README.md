# Published baseline sweep reports

These two CSVs are exact copies from `tpu_baseline/results/` at baseline commit
`2d5b8073e8d2423c8e0e6a96be7ce337d6f80256`, used to correct the report's
evaluation description and add learning-rate coverage.

- `hp_report_width_depth_vanthang001.csv`: six configurations, including the
  default width 256/depth 2/LR 0.001, with mean tau 0.47338518586095407.
- `hp_report_lr_giahan001.csv`: three learning rates at width 256/depth 2,
  including an independently executed LR 0.001 reference with mean tau
  0.4730808353136614.

Every row reports five folds, 50 epochs and 64 configurations per step, including
on the largest graph. Each study's deltas and confidence intervals refer to its
own default execution. They must not be reassigned to the other reference
without recomputing paired comparisons from per-graph results.

The report's main baseline comparison uses the vanthang001 default, not the
earlier three-fold figures. The LR study retains 0.001 because 0.003's gain
(0.0061616) is below the predeclared 0.01 threshold, despite a positive interval.
Published width and depth improvements are separate; their combined setting is
untested. No configs-per-step sweep results are published at this commit.

## Recommendation in the report

Width 512/depth 2 and width 256/depth 4 both pass the predeclared rule against
the default (`delta > 0.01` and `ci_lo > 0`). Depth 3 does not. Their mean scores
are nearly equal, but the published intervals do not directly compare them.
The report recommends width 256/depth 4 at LR 0.001 as the economical tested
candidate for follow-up: 8.1 versus 12.0 seconds per epoch and 2.5 versus 4.2 GB
for width 512/depth 2. This is a cost-based recommendation, not an assertion of
statistical equivalence or a completed final configuration decision. Width
256/depth 2 remains the historical reference. No new training is implied.

The numerical CSV fields were checked against the revised table and prose.
The confidence intervals here are the original cluster report outputs, not
newly recomputed intervals. See the corresponding handoff documents on the
baseline branch for archive verification and full execution provenance.

## Comparison limits

The baseline reference's 348,673 parameters (these CSVs) and A0's 795,999
parameters (`../ablation/report.md`) show that equal layer count and width do
not imply equal capacity. The historical main model also trains longer
(100 epochs NLP, 150 XLA versus the baseline sweeps' 50). The report treats
that end-to-end comparison as descriptive, not an architecture-only effect.

The baseline code at the pinned commit sets `FINAL_TTA=1`,
`VAL_CONFIGS=1000` and `FINAL_VAL_CONFIGS=3000`. The frozen A-series code uses
ten final shuffles and checks its own evaluation manifest. The report does
not claim a common manifest across these separately executed studies.
