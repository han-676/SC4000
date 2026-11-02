# TpuGraphs TGraph Ablation Study — Team Handoff

**Status:** execution plan for the next project phase  
**Prepared:** 2026-11-01  
**Audience:** three teammates and the AI assistants helping them  
**Primary collection:** `layout:nlp:default`  
**Primary study:** leave-one-out ablation A0–A6

> Give this entire document to each teammate's AI before asking it to edit code or prepare jobs. The AI must read the
> document fully. Humans run the experiments on the TC1 SLURM cluster; the AI writes/reviews code, job scripts, checks,
> and analysis tools. The AI must not invent experimental results.

---

## 1. Project in one paragraph

This project predicts the relative runtime of compiler configurations in the Google TpuGraphs dataset. A machine-learning
program is represented as a computational graph; each graph has many layout configurations and measured runtimes. The
layout task is to rank configurations from fastest to slowest. The primary metric is graph-level Kendall's tau, averaged
over held-out graphs. We reimplemented the TGraph model in PyTorch and now want to explain which components make it work.

The main study is a strict **leave-one-out ablation**: start from one complete reference model, remove or replace exactly
one component per variant, keep everything else fixed, and report every result. This is not hyperparameter tuning.

---

## 2. Scientific distinction: ablation versus tuning

### Ablation

Question: **Why does the model work, and what does each component contribute?**

- Remove or replace one component.
- Keep data, folds, seed, epochs, optimizer, and evaluation fixed.
- Report every result, including no effect or an improvement after removal.
- Do not select the winning variant and call it the new model.

### Hyperparameter tuning

Question: **Which setting gives the highest validation score?**

- Vary values such as learning rate, hidden size, or epoch count.
- Select the best value.
- This is not the purpose of the A-series study.

Settings such as training length, configurations per step, and configuration cap can be studied later as predeclared
**design-sensitivity experiments**. They must not be used to tune A0 after inspecting the ablation results.

### Incremental analysis

An additive ladder starts from a weak TpuGraphs-like model and adds components until it reaches TGraph. It answers a
different question and may produce different component effects because components interact. It is optional and must be
called an **incremental analysis**, not the main ablation study.

---

## 3. Dataset and metric

The immediate study uses `layout:nlp:default`:

- approximately 198 official training graphs;
- 20 official validation graphs;
- 17 test graphs;
- layouts are close to compiler defaults, so runtimes contain many near-ties;
- the collection has enough graphs for more stable paired comparisons than XLA.

Each graph `.npz` contains:

- `node_feat`: `N × 140`;
- `node_opcode`: `N`;
- `edge_index`: `E × 2`;
- `node_config_ids`: indices of configurable nodes;
- `node_config_feat`: `C × n_config_nodes × 18`, with categorical values `-1..5`;
- `config_runtime`: runtime for each configuration.

For predicted scores `s` and runtimes `r`, Kendall's tau measures ranking agreement. The implementation follows the
convention that lower predicted scores mean faster configurations. A tau of `1` is a perfect ranking, `0` is random, and
`-1` is reversed.

The statistical unit is the **graph**, not an individual configuration.

---

## 4. Model being studied

The complete model is a TGraph-style network:

1. Keep configurable nodes and their one-hop neighbours.
2. Merge duplicate configurations, retaining the minimum runtime.
3. Z-score numeric node features.
4. Encode opcode with a learned embedding.
5. Encode node layouts and configuration values with one shared categorical embedding.
6. Apply a two-layer input MLP with hidden size 256.
7. Apply two blocks containing:
   - instance normalization;
   - GraphSAGE neighbour-message sum;
   - concatenation of self and neighbour information;
   - L2 normalization;
   - channel/SE attention;
   - cross-configuration attention;
   - residual update.
8. Mean-pool over nodes and output one score per configuration.
9. Train with pairwise hinge ranking loss and AdamW.

Important defaults for `layout:nlp:default`:

```text
SEED=42
K_FOLDS=5
CONFIGS_PER_GRAPH=64
EVAL_CHUNK=64
FINAL_TTA=10
EPOCHS=50
MAX_CONFIGS=10000
PRUNE_HOPS=1
DEDUP=True
ADJ_MODE="sage_sum"
HIDDEN=256
N_BLOCKS=2
OP_EMB=16
CAT_EMB=4
SELF_ATTN=True
CROSS_ATTN=True
INST_NORM=True
LAYOUT_PAD_FIX=True
ADD_CFG_FLAG=True
```

These values must be checked against the actual frozen `~/tpu_nlp_default/tpu_nlp.py`. The source snapshot used for A0
is authoritative. If a listed value differs, stop and resolve the discrepancy before submitting jobs.

---

## 5. Evidence already obtained

Completed grouped-CV results currently recorded include approximately:

| Collection | Mean graph-level CV tau |
|---|---:|
| `layout:nlp:random` | 0.911 |
| `layout:nlp:default` | 0.558 |
| `layout:xla:random` | 0.429 |
| `layout:xla:default`, original eval-128 run | 0.332 |
| `layout:xla:default`, aligned eval-64 run | 0.394 |

Existing paired XLA-default findings:

- Rescoring saved checkpoints with `EVAL_CHUNK=64` instead of 128 improved tau by about `+0.0250`, with 61/68 graphs
  improving.
- Fresh training/evaluation aligned at 64 reached about `0.3940`.
- Removing cross-configuration attention from the aligned run reduced tau by about `-0.1381`; 56/68 graphs regressed.

These results show that inference context is material. They do **not** replace the A-series study on NLP-default, and
they must not be presented as if they used the same split as the published TGraph paper.

Known engineering pitfalls:

- `g.cfg(rows)` must preserve the exact requested row order. Sorting internally misaligns scores and labels.
- Cross-attention makes scores depend on the other configurations in the same forward-pass list.
- The evaluation chunk should match training list size for the primary protocol: 64 for default collections.
- A completed `done_fold*.json` can make a rerun silently skip; every variant needs its own output directory.
- `OUT` was historically computed before `--set`, so merely passing `OUT=...` may not isolate variants.
- A one-config graph requires sampler minimum 1, not 2.
- `train-graph tau` is a training diagnostic, never a validation result.
- Do not compare our absolute grouped-CV scores directly with TGraph's differently constructed folds.

---

## 6. The main A0–A6 study

| ID | Variant | Single intended change | Implementation status |
|---|---|---|---|
| A0 | Full reference | none | existing model, but protocol must be audited |
| A1 | No cross-config attention | `CROSS_ATTN=False` | switch exists |
| A2 | No channel/SE attention | `SELF_ATTN=False` | switch exists |
| A3 | No graph edges | `USE_EDGES=False` | new switch required |
| A4 | Numeric category encoding | `CAT_ENCODING="numeric"` | new switch required |
| A5 | No instance normalization | `INST_NORM=False` | switch exists |
| A6 | No layout-padding fix | `LAYOUT_PAD_FIX=False` | switch exists |

The main table contains all seven rows. “Run A3 first” is an execution priority, not permission to omit the other rows.

### A3 implementation contract

Add `USE_EDGES=True` to the settings block. When false:

- keep the identical pruned node set;
- keep all static node/configuration features;
- replace the neighbour aggregate with zeros of the same shape;
- keep `f2` input/output shapes unchanged;
- do not remove the GraphSAGE parameters or change hidden size;
- do not change pooling, loss, sampling, or preprocessing.

This isolates message passing while keeping the rest of the model as comparable as possible.

### A4 implementation contract

Add `CAT_ENCODING="embedding"` to the settings block. The default must preserve the existing model exactly.

For `CAT_ENCODING="numeric"`:

- use the original categorical values `-1..5`, including `-1` padding after the padding policy is applied;
- scale each value by `1/5`;
- apply one shared `nn.Linear(1, CAT_EMB)` projection to each scalar;
- use the same projection for node-layout and configuration slots;
- preserve `CAT_EMB=4` output channels per slot;
- preserve all downstream tensor dimensions;
- do not change opcode encoding or numeric node-feature normalization.

This tests the categorical-embedding design while avoiding a simultaneous architecture-size change downstream.

### Existing-switch contracts

- A1 changes only `CROSS_ATTN` and allows the corresponding merge input dimension to change as required by the existing
  implementation. A1 must train from scratch; its checkpoint is not compatible with A0.
- A2 changes only `SELF_ATTN`.
- A5 changes only `INST_NORM`.
- A6 changes only `LAYOUT_PAD_FIX`; all categorical encoding remains enabled.

---

## 7. Protocol gate before any full run

Person 1 owns this gate. No A-series full job starts until it passes.

### 7.1 Retrieve and audit the actual NLP-default package

Required artifacts:

- cluster `tpu_nlp.py` source;
- `run_all.sh`, `train_fold.sh`, `quick_check.sh`, and `status.sh`;
- fold assignment information;
- existing `done_fold*.json` and `history_fold*.csv`;
- any saved checkpoints intended for C-series rescoring;
- source/settings hashes if available.

The local repository currently has strong XLA evidence but may not contain the complete NLP-default snapshot. Do not
assume that the recorded `0.558` run is reusable until its source and evaluation settings are verified.

### 7.2 Resolve evaluation context

Primary protocol:

```text
CONFIGS_PER_GRAPH=64
EVAL_CHUNK=64
FINAL_TTA=10
```

First rescore existing NLP-default checkpoints at chunk 64 if possible. If their best checkpoints were selected under a
different evaluation context and the difference is material, run a fresh aligned A0.

### 7.3 Freeze evaluation rows

Recommended primary evaluation manifest:

- fixed deterministic configuration indices independent of runtime labels;
- 1,000 rows per graph for checkpoint monitoring;
- 3,000 rows per graph for final fold evaluation, or every retained row if affordable;
- identical indices for A0–A6;
- manifest saved and hashed.

The existing runtime-rank-stratified selection may be retained as a secondary legacy score. Do not mix row-selection
methods across variants. If changing to the manifest would make the project schedule infeasible, document the decision to
retain the legacy selection and use it identically for every A-series run.

### 7.4 Freeze the experiment version

After merging A3/A4 infrastructure:

1. Run A0 quick check with default settings.
2. Run quick checks for A1–A6.
3. Confirm default model parameter count and forward outputs match the pre-change A0 implementation.
4. Confirm fold and evaluation-manifest hashes match across variants.
5. Create one commit/source archive and record its hash.
6. Do not modify model or evaluation code during A0–A6 execution.

If a genuine bug is discovered after jobs start, stop all variants, fix it centrally, invalidate affected outputs, and
restart the reference and variants from the new frozen version.

---

## 8. Output isolation and metadata

Add a setting:

```python
VARIANT = "a0_full"
```

Parse overrides first, then derive the output path:

```python
OUT = BASE / f"out_{VARIANT}"
OUT.mkdir(parents=True, exist_ok=True)
```

Do not allow two variants to share output or log directories.

Required directory names:

```text
out_a0_full/
out_a1_no_cross/
out_a2_no_se/
out_a3_no_edges/
out_a4_numeric/
out_a5_no_instnorm/
out_a6_no_padfix/
```

Each directory must include `experiment.json` containing at least:

```json
{
  "variant": "a3_no_edges",
  "reference": "a0_full",
  "collection": "layout:nlp:default",
  "seed": 42,
  "source_hash": "...",
  "fold_hash": "...",
  "evaluation_manifest_hash": "...",
  "command": "...",
  "changed_settings": {"USE_EDGES": false},
  "all_effective_settings": {}
}
```

The program should validate that the current effective settings differ from the recorded A0 settings only in the allowed
keys for that variant.

---

## 9. Three-person allocation

The work is divided by responsibility, but the final experiments are not three independent codebases. Persons 2 and 3
develop their assigned switches separately; Person 1 integrates them and freezes one shared source version. Every final
A0–A6 run must use that exact frozen version, the same folds, the same seed, and the same evaluation protocol.

### Person 1 — protocol, A0, inference, and aggregation

**Purpose:** make every experiment scientifically comparable and turn the completed fold artifacts into the final evidence.

Person 1 will:

1. Retrieve and audit the current `layout:nlp:default` package and its existing artifacts.
2. Confirm the reference settings, particularly `CONFIGS_PER_GRAPH=64`, `EVAL_CHUNK=64`, `SEED=42`, folds, epochs,
   optimizer, and configuration cap.
3. Determine whether the existing full-model result can be reused or whether A0 needs a fresh aligned run.
4. Create and freeze the evaluation configuration manifest used by every variant.
5. Implement variant-specific output directories and complete experiment metadata.
6. Review the focused patches and checks supplied by Persons 2 and 3.
7. Merge their work and freeze one common source version for all final runs.
8. Run A0, the complete reference model.
9. Reuse the A0 checkpoints for inference-sensitivity experiments:
   - C1: `FINAL_TTA=1` versus 10;
   - C2: `EVAL_CHUNK=32`, 64, and 128.
10. Collect all `done_fold*.json`, histories, metadata, logs, and runtime information from A0–A6.
11. Produce the paired per-graph and per-family analysis, confidence intervals, wins/losses, and final tables.

Person 1 must not:

- modify the reference architecture based on A1–A6 results;
- change folds, evaluation rows, seed, or epochs between variants;
- silently exclude a failed, weak, or unexpected result;
- describe C1/C2 as model-component ablations.

Outputs:

```text
out_a0_full/
results/inference_sensitivity.csv
results/ablation_summary.csv
results/ablation_summary.md
```

Expected training workload: A0 is approximately 3.75 GPU-hours, plus relatively inexpensive checkpoint rescoring. Person
1 has less training because this role also owns integration, reproducibility checks, and statistical analysis.

### Person 2 — architecture ablations

**Purpose:** measure how attention and computational-graph connectivity contribute to the model.

Person 2 owns:

- A1 `CROSS_ATTN=False`;
- A2 `SELF_ATTN=False`;
- A3 `USE_EDGES=False`;
- implementation and focused tests for `USE_EDGES`.

Person 2 will:

1. Verify that the existing `CROSS_ATTN` and `SELF_ATTN` switches remove only their intended modules.
2. Implement `USE_EDGES` according to the A3 contract in Section 6.
3. Ensure A3 preserves the node set, features, hidden dimensions, GraphSAGE `f2` dimensions, pooling, optimizer, and loss;
   only the neighbour aggregate becomes zero.
4. Add focused quick checks proving finite outputs, valid gradients, unchanged configuration ordering, and the intended
   effective-setting difference.
5. Work on the `ablation/architecture` branch or an isolated copy and give the patch plus quick-check evidence to Person 1.
6. Wait for Person 1 to merge and freeze the common experiment source.
7. Run all five folds for A3, A1, and A2 from that frozen source, in the priority order below.
8. Monitor jobs and return all completed artifacts and warnings to Person 1 without selecting results by score.

Execution priority:

```text
A3 -> A1 -> A2
```

Outputs:

```text
out_a1_no_cross/
out_a2_no_se/
out_a3_no_edges/
```

Person 2 must not:

- alter data preparation, feature encoding, folds, seed, epochs, or evaluation;
- make separate “helpful” architecture changes in an ablation variant;
- run the final study from an unmerged personal source snapshot;
- discard a variant because its result contradicts the paper or expectation.

Expected training workload: three variants × five folds × approximately 0.75 hours = about 11.25 GPU-hours.

### Person 3 — feature/preprocessing ablations

**Purpose:** measure how categorical representation, instance normalization, and the layout-padding treatment contribute.

Person 3 owns:

- A4 `CAT_ENCODING="numeric"`;
- A5 `INST_NORM=False`;
- A6 `LAYOUT_PAD_FIX=False`;
- implementation and focused tests for `CAT_ENCODING`.

Person 3 will:

1. Implement `CAT_ENCODING` according to the A4 contract in Section 6.
2. Prove that the default `CAT_ENCODING="embedding"` path is backward-compatible with the pre-change A0 model.
3. Implement the numeric path using the original `-1..5` values, scaling by `1/5`, and one shared scalar-to-`CAT_EMB`
   projection for node-layout and configuration values.
4. Preserve all downstream feature dimensions and leave opcode encoding and numeric node-feature normalization unchanged.
5. Verify that the existing `INST_NORM` and `LAYOUT_PAD_FIX` switches change only their intended behaviour.
6. Add focused quick checks for shapes, finite outputs, gradients, category ranges, configuration ordering, and the intended
   effective-setting difference.
7. Work on the `ablation/features` branch or an isolated copy and give the patch plus quick-check evidence to Person 1.
8. Wait for Person 1 to merge and freeze the common experiment source.
9. Run all five folds for A4, A5, and A6 from that frozen source, in the priority order below.
10. Return every completed artifact and warning to Person 1 without selecting results by score.

Execution priority:

```text
A4 -> A5 -> A6
```

Outputs:

```text
out_a4_numeric/
out_a5_no_instnorm/
out_a6_no_padfix/
```

Person 3 must not:

- alter graph connectivity, attention, folds, seed, epochs, or evaluation;
- combine numeric encoding with another preprocessing change;
- run the final study from an unmerged personal source snapshot;
- discard a null or counterintuitive result.

Expected training workload: three variants × five folds × approximately 0.75 hours = about 11.25 GPU-hours.

### How the three roles connect

```text
Person 2: architecture patch and checks --+
                                          +--> Person 1 merges, audits, and freezes one source
Person 3: feature patch and checks -------+                         |
                                                                    v
                         Persons 1, 2, and 3 run assigned variants
                                                                    |
                                                                    v
                         Person 1 aggregates paired results and C-series rescoring
```

Persons 2 and 3 may implement their changes in parallel. They must not begin the final five-fold runs until Person 1 has
announced the frozen source hash, fold hash, evaluation-manifest hash, and approved commands. Once execution begins, no
role changes shared model or evaluation code without invalidating and restarting the affected experiment set.

### Workload summary

| Person | Main experiments | Approximate training workload | Additional responsibility |
|---|---|---:|---|
| Person 1 | A0, C1, C2 | 3.75 GPU-hours plus rescoring | protocol, integration, statistics |
| Person 2 | A1, A2, A3 | 11.25 GPU-hours | architecture implementation and checks |
| Person 3 | A4, A5, A6 | 11.25 GPU-hours | feature implementation and checks |

### Branches or working copies

Use separate branches or copies during implementation:

```text
ablation/protocol
ablation/architecture
ablation/features
```

Person 1 integrates and freezes the final package. After the freeze, all three people execute from the same source hash.
Do not independently patch the cluster copies after freezing.

---

## 10. SLURM execution

Cluster context:

- partition: `UGGPU-TC1`;
- QoS: `normal`;
- GPU: V100 32 GB;
- wall-time limit: 6 hours;
- environment activation: `source ~/tpu_nlp/activate_env.sh`;
- jobs stop safely and resubmit when the training stage returns code 3.

There is conflicting historical documentation about whether two GPU jobs can actually run simultaneously or whether only
two jobs can be queued while one GPU runs. Person 1 must verify using `squeue`/account limits before estimating wall time.

The existing interface is conceptually:

```bash
python tpu_nlp.py --stage check --set NAME=value
python tpu_nlp.py --stage train --fold 0 --hours 5.5 --set NAME=value
```

The job wrappers pass overrides through `EXTRA`. After the new variant infrastructure exists, expected commands resemble:

```bash
EXTRA="--set VARIANT='a1_no_cross' CROSS_ATTN=False EVAL_CHUNK=64" bash run_all.sh
EXTRA="--set VARIANT='a3_no_edges' USE_EDGES=False EVAL_CHUNK=64" bash run_all.sh
EXTRA="--set VARIANT='a4_numeric' CAT_ENCODING='numeric' EVAL_CHUNK=64" bash run_all.sh
```

These examples must be checked against the merged parser and shell quoting before use. The quick check must print the
effective settings and output directory so the operator can confirm the intended variant.

Minimum pre-submit evidence for every variant:

- `CHECK OK`;
- finite forward scores;
- nonzero gradients through intended active modules;
- configuration-order assertion passes;
- fold hash matches A0;
- evaluation-manifest hash matches A0;
- output directory is unique;
- effective-setting diff contains only the intended key(s).

Suggested status report after submission:

```text
Variant:
Source hash:
Command:
Job IDs:
Effective-setting diff vs A0:
Quick-check result:
Finished folds:
Problems/warnings:
```

---

## 11. Runtime estimate

Historical NLP-default time is approximately 0.75 GPU-hours per fold.

```text
7 variants × 5 folds × 0.75 hours ≈ 26.25 GPU-hours
```

Estimated wall time:

- one active GPU: approximately 26–30 hours;
- two active GPUs with efficient scheduling: approximately 13–16 hours;
- if a verified, protocol-identical A0 is reusable: subtract about 3.75 GPU-hours.

Staffing speeds implementation, checking, monitoring, and analysis. It only reduces training wall time when people have
independent GPU capacity or the cluster permits concurrent GPU jobs.

---

## 12. Statistical analysis

For every held-out graph `g`, calculate:

```text
delta_g = tau_variant_g - tau_A0_g
```

The summary tool must report:

- A0 mean tau;
- variant mean tau;
- mean paired delta;
- median paired delta;
- 95% confidence interval for the mean paired delta;
- number of graphs improved, worsened, and tied;
- best epoch and last-epoch tau by fold;
- runtime and effective configurations per step.

Primary uncertainty estimate:

- paired family-cluster bootstrap, resampling model families and retaining their graphs.

Secondary estimates:

- paired graph bootstrap for comparability with earlier artifacts;
- optional paired sign or Wilcoxon test, clearly labelled secondary.

Do not rely on fold-mean differences alone. Folds contain different numbers and difficulties of graphs.

Interpretation guide for NLP-default:

- `|delta| >= 0.02` with a confidence interval excluding zero: meaningful contribution;
- `0.01 <= |delta| < 0.02`: modest contribution;
- `|delta| < 0.01`: inconclusive under one seed; repeat A0 and the variant with seeds 1 and 2 before making a claim.

These thresholds are interpretation guides, not criteria for selecting a new model.

The final table template:

| ID | Variant | Mean tau | Paired delta vs A0 | 95% family-bootstrap CI | Better / worse / tied | Last-epoch delta |
|---|---|---:|---:|---|---|---:|
| A0 | Full |  | — | — | — |  |
| A1 | No cross-config attention |  |  |  |  |  |
| A2 | No SE attention |  |  |  |  |  |
| A3 | No graph edges |  |  |  |  |  |
| A4 | Numeric encoding |  |  |  |  |  |
| A5 | No instance norm |  |  |  |  |  |
| A6 | No padding fix |  |  |  |  |  |

Never fill missing cells with expected or paper-reported results.

---

## 13. Supporting analyses after A0–A6

### C-series: inference sensitivity

These reuse saved A0 checkpoints and do not retrain:

- C1: `FINAL_TTA=1` versus 10;
- C2: `EVAL_CHUNK=32`, 64, and 128;
- C3: single model versus fold ensemble versus full-data model, only if a defensible evaluation design is available.

Call this **inference sensitivity analysis**, not the main model ablation.

### B-series: data and training sensitivity

Do not start these until A0–A6 are complete and reviewed. Candidate later studies:

- B1: `DEDUP=False`;
- B2: `PRUNE_HOPS=0` or 2;
- B3: fewer configurations per training step;
- B4: normalized GCN adjacency;
- B5: `ADD_CFG_FLAG=False`;
- B6: configuration cap;
- B7: training length;
- B8: ListMLE or MSE instead of hinge ranking loss.

Some are strict component removals; others are sensitivity experiments. Predeclare the hypothesis and tested values. Do not
pick a winner and retroactively describe the exercise as an ablation.

### Cross-collection confirmation

After interpreting NLP-default, repeat only the strongest two or three findings on `layout:xla:random`. XLA has fewer
graphs and larger variance, so small effects are difficult to establish.

### Optional additive ladder

Only if time and report space permit, run a 4–5 rung TpuGraphs-like-to-TGraph ladder on NLP-default. Label it incremental
analysis and state the addition order because interactions make order matter.

---

## 14. Definition of done

The A-series phase is complete when:

1. A0–A6 used one frozen source version.
2. All five folds finished for every variant.
3. Every output has settings, source, fold, and evaluation-manifest metadata.
4. Every held-out graph has a final tau for every variant.
5. Paired family-bootstrap and graph-bootstrap summaries exist.
6. Best-epoch and last-epoch comparisons exist.
7. No result is silently excluded because it was weak or unexpected.
8. The report distinguishes our grouped-CV protocol from TGraph's published protocol.
9. C-series results are labelled inference sensitivity.
10. Unrun experiments remain explicitly marked as planned, not reported as findings.

---

## 15. Copy-paste prompts for each teammate's AI

Each person should attach or paste this complete document first, then use the relevant prompt below.

### Common instruction for every AI

```text
Read TPUGRAPHS_ABLATION_TEAM_HANDOFF.md completely before acting. Treat it as the current project plan.
Do not run training experiments locally or invent results. The human runs jobs on the TC1 SLURM cluster.
Preserve full-model defaults, make only your assigned changes, and provide code/job scripts plus quick-check commands.
Do not alter folds, seeds, epochs, optimizer, evaluation rows, or unrelated model components.
Call out any conflict between the document and the actual source before editing.
```

### Person 1 prompt

```text
You are the protocol and analysis owner. Audit the actual layout:nlp:default package and existing artifacts.
Implement variant-specific output isolation and complete experiment metadata. Verify CONFIGS_PER_GRAPH=64 and
EVAL_CHUNK=64, create/freeze the evaluation manifest, and establish whether A0 must be rerun. Prepare A0 and
checkpoint-only C1/C2 rescoring. Build the paired analysis tool using family-cluster bootstrap, with graph bootstrap
as a secondary result. Do not change model architecture. Before any full run, provide the source/settings diff,
quick-check command, expected output, and a concise protocol-gate checklist for the human.
```

### Person 2 prompt

```text
You own architecture ablations A1, A2, and A3. Validate the existing CROSS_ATTN and SELF_ATTN switches, and implement
USE_EDGES according to the no-edge contract in the handoff: zero only the neighbour aggregate while preserving node set,
features, f2 dimensions, pooling, and all other settings. Work on your own branch/copy. Add focused checks proving each
variant changes only the intended component. Do not submit full jobs until Person 1 merges and freezes the shared source.
Then provide exact commands for A3, A1, and A2 in that priority order and a status template for results.
```

### Person 3 prompt

```text
You own feature/preprocessing ablations A4, A5, and A6. Implement CAT_ENCODING with the default embedding path exactly
backward-compatible and a numeric path using shared scaled-scalar projection to CAT_EMB channels for layouts and configs.
Validate the existing INST_NORM and LAYOUT_PAD_FIX switches. Work on your own branch/copy and add focused checks proving
only the intended component changes. Do not submit full jobs until Person 1 merges and freezes the shared source. Then
provide exact commands for A4, A5, and A6 in that priority order and a status template for results.
```

---

## 16. Sources and project records

- TpuGraphs paper: <https://arxiv.org/abs/2308.13490>
- TGraph paper: <https://arxiv.org/abs/2405.16623>
- Published TGraph article: <https://doi.org/10.3389/frai.2025.1605539>
- Project result log: `experiments/RESULTS.md`
- Data findings: `experiments/DATA_FINDINGS.md`
- Experiment registry: `experiments/registry.csv`
- Existing XLA comparison artifacts: `experiments/results/`
- Longer original planning context: `/Users/ngvanthang/University/Year-4/Sem-1/SC4000/TPUGRAPHS_ABLATION_CONTEXT.md`

