# TpuGraphs TGraph Ablation Study: Team Handoff v2

**Status:** execution plan for the ablation phase. **This file replaces v1.**
**Audience:** three teammates and the AI assistants helping them.
**Primary collection:** `layout:nlp:default`
**Main study:** leave-one-out ablation A0–A6, plus a seed-noise reference (A0 × 3 seeds).

> Give this entire document to each teammate's AI before asking it to edit code or prepare jobs. The AI must read it
> fully. Humans run experiments on the TC1 SLURM cluster. The AI writes and reviews code, job scripts, checks and
> analysis tools. **The AI must not invent experimental results.** If the document and the actual source disagree, the
> AI must stop and report the conflict before editing.

---

## 0. What changed from v1 (for reviewers)

| # | Change | Why |
|---|---|---|
| 1 | Seeds split into `DATA_SEED` (folds, config cap, evaluation rows) and `TRAIN_SEED` (model init, sampling) | In the old code, `SEED` also drives the fold tie-break and the 10k config sample. Changing it for seed runs would silently change folds and evaluation rows. |
| 2 | A0 runs with **3 training seeds** from the start | Measures run-to-run noise. Effect thresholds come from this measurement, not from guesses. |
| 3 | A0 is always **rerun from the frozen source** | Avoids a long audit of the old 0.558 run. The old run remains a reference only. |
| 4 | Variants defined once in a `VARIANTS` preset table; `--set VARIANT=x` applies the flags | The folder name and the actual change can never disagree. |
| 5 | `EVAL_CHUNK=64`, `CONFIGS_PER_GRAPH=64` written as defaults in the frozen source | No command has to remember an override. |
| 6 | A1 (no cross-attention) **keeps tensor shapes** (zero-fill) | Same rule as A3/A4: remove information, not capacity. |
| 7 | A4 rule for non-configurable nodes + label "configs + layout" | The projection bias would otherwise change non-configurable nodes as well. |
| 8 | Per-variant list of modules allowed to get zero gradient | The gradient check would otherwise fail on correct code. |
| 9 | Skeleton-first workflow with marked edit regions | Persons 2 and 3 never edit the same lines as Person 1 or each other. |
| 10 | Own cluster account per person + setup checklist + hash checks | Avoids the 2-job limit collision; proves everyone runs the same code on the same data. |
| 11 | Unique job and log names per variant | Logs from different variants can't be confused. |
| 12 | Last-epoch model also gets a final evaluation | The "last-epoch delta" column becomes a like-for-like number. |
| 13 | Fixed result-return format and location | Person 1 can aggregate without chasing files. |
| 14 | Section 16 references to private local files removed | Teammates don't have them. |

---

## 1. Project in one paragraph

This project predicts the relative runtime of compiler configurations in the Google TpuGraphs dataset.

- **Graphs and configurations:** a machine-learning program is a computational graph. Each graph has many layout
  configurations with measured runtimes. The task is to rank configurations from fastest to slowest.
- **Metric:** graph-level Kendall's τ, averaged over held-out graphs.
- **This phase:** we re-implemented TGraph in PyTorch and now want to explain **which components make it work**. The
  study is a strict **leave-one-out ablation**: start from one complete reference model, remove or replace exactly one
  component per variant, keep everything else fixed, and report every result. **This is not hyperparameter tuning.**

---

## 2. Ablation vs tuning vs incremental analysis

| | Ablation (this study) | Hyperparameter tuning | Incremental analysis |
|---|---|---|---|
| Question | Why does the model work? What does each part contribute? | Which values score highest? | How do we get from a weak baseline to the full model? |
| Change | remove/replace **one component** | vary settings (lr, size, epochs) | add components one by one |
| Selection | none: report everything | keep the best | none: report the ladder |

**Rules:**
- **Never pick a "winning" variant** and call it the new model.
- **Never change A0** after seeing A1–A6 results.
- **B-series studies** (training length, configs per step, config cap) are later, predeclared *design-sensitivity*
  experiments. They aren't tuning, and they aren't part of A0–A6.
- **The optional additive ladder** must be called *incremental analysis*.

---

## 3. Dataset and metric

`layout:nlp:default`:
- ≈198 official training graphs, 20 validation, 17 test;
- train + valid are merged into **218 graphs** for 5-fold CV;
- layouts are near compiler defaults, so runtimes have many near-ties;
- it has more graphs than xla, so paired comparisons are more stable.

Each `.npz` contains:
- `node_feat` (N × 140);
- `node_opcode` (N);
- `edge_index` (E × 2);
- `node_config_ids`;
- `node_config_feat` (C × n_cfg × 18, categorical values −1..5);
- `config_runtime` (C).

Lower predicted score = faster. τ = 1 is perfect, 0 random, −1 reversed. **The statistical unit is the graph.**

---

## 4. The model being studied (A0)

1. Keep configurable nodes + 1-hop neighbours (`PRUNE_HOPS=1`).
2. Merge duplicate configurations, keeping the minimum runtime (`DEDUP=True`).
3. Z-score the 134 numeric node features. Add an is-configurable flag (`ADD_CFG_FLAG=True`).
4. Opcode → learned embedding (16).
5. Node layout values (cols 134–139) and configuration values → **one shared categorical embedding**: 7 codes × 4
   channels. Layout slots beyond the tensor rank are set to −1 (`LAYOUT_PAD_FIX=True`).
6. Input MLP 256 → 256 (GELU).
7. Two blocks: instance norm → GraphSAGE neighbour sum (`f1`) → concat with self → `f2` → L2 norm → SE channel
   attention → cross-configuration attention → merge → residual.
8. Mean pool over nodes → linear → one score per configuration.
9. Pairwise hinge loss (margin 1), AdamW (lr 1e-3, wd 1e-5), 5% warm-up, cosine schedule, gradient clip 1.0.

**Frozen A0 defaults for `layout:nlp:default`** (these must be the literal defaults in the frozen source):
```text
DATA_SEED=42  TRAIN_SEED=42  K_FOLDS=5  FOLDS_KEEP=4
CONFIGS_PER_GRAPH=64  EVAL_CHUNK=64  FINAL_TTA=10  VAL_CONFIGS=1000  FINAL_VAL_CONFIGS=3000
EPOCHS=50  EVAL_EVERY=2  MAX_CONFIGS=10000  PRUNE_HOPS=1  DEDUP=True  ADJ_MODE="sage_sum"
HIDDEN=256  N_BLOCKS=2  OP_EMB=16  CAT_EMB=4
SELF_ATTN=True  CROSS_ATTN=True  INST_NORM=True  LAYOUT_PAD_FIX=True  ADD_CFG_FLAG=True
USE_EDGES=True  CAT_ENCODING="embedding"
GPU_MEM_FRACTION=0.6  USE_AMP=False  GRAD_CKPT=True
LR=1e-3  WEIGHT_DECAY=1e-5  WARMUP_FRAC=0.05  LR_MIN_FRAC=0.05  CLIP_NORM=1.0
```

**Things to check when building the frozen source:**
- **`EVAL_CHUNK`:** the old `~/tpu_nlp_default/tpu_nlp.py` has `EVAL_CHUNK = 128` as its default. The earlier 0.558 run
  used 64 through an override. **The frozen source must have 64 as the default.**
- **`GPU_MEM_FRACTION`:** it controls how many configs per step large graphs get (via the `Sizer`), so it is a
  training setting, not an operational one. It must not be overridden.

---

## 5. Evidence already obtained (context, not A-series results)

| Collection | Mean graph-level CV τ |
|---|---:|
| nlp:random | 0.911 |
| nlp:default (old run, eval chunk 64 via override) | 0.558 |
| xla:random | 0.429 |
| xla:default, eval chunk 128 | 0.332 |
| xla:default, eval chunk 64 | 0.394 |

Earlier xla:default findings:
- **Rescoring at chunk 64 instead of 128:** +0.025, with 61/68 graphs improved.
- **Removing cross-attention:** −0.138, with 56/68 graphs worse. That run used the *old* `CROSS_ATTN=False`, which also
  **shrinks the merge layer**, so it isn't the same implementation as A1 here. It is ~5× TGraph's published −0.027, so
  treat it as unconfirmed until A1 runs.

**The old nlp:default run** (code, logs, `done_fold*.json`, checkpoints) exists in the teammate handoff folder
`teammate_handoff_20261024/layout_nlp_default/`. It is a **reference only**; A0 is rerun from the frozen source.

**Known engineering pitfalls:**
- `g.cfg(rows)` must return rows in the requested order. Sorting internally misaligns scores and labels.
- Cross-attention makes a config's score depend on the other configs in the same forward-pass list.
- A finished `done_fold*.json` makes a rerun silently skip, so every variant needs its own output folder.
- In the old code, `OUT` is computed before `--set` is parsed, so `--set OUT=...` doesn't isolate variants.
- A one-config graph requires a sampler minimum of 1, not 2.
- **Train-graph τ is a training diagnostic, never a validation result.**
- Don't compare our grouped-CV absolute scores with TGraph's differently built folds.

---

## 6. The A-series

| ID | `VARIANT` name | Single intended change | Owner | Implementation |
|---|---|---|---|---|
| A0 | `a0_full` | none (TRAIN_SEED 42) | P1 | – |
| A0′ | `a0_seed1` | `TRAIN_SEED=1` | P1 | seed noise only |
| A0″ | `a0_seed2` | `TRAIN_SEED=2` | P1 | seed noise only |
| A1 | `a1_no_cross` | `CROSS_ATTN=False` | P2 | **existing switch must be changed to zero-fill** |
| A2 | `a2_no_se` | `SELF_ATTN=False` | P2 | existing switch |
| A3 | `a3_no_edges` | `USE_EDGES=False` | P2 | new |
| A4 | `a4_numeric` | `CAT_ENCODING="numeric"` | P3 | new |
| A5 | `a5_no_instnorm` | `INST_NORM=False` | P3 | existing switch |
| A6 | `a6_no_padfix` | `LAYOUT_PAD_FIX=False` | P3 | existing switch |

A0′ and A0″ are **not ablations**. They measure how much A0 itself moves when only the training seed changes. All seven
A-rows go in the main table. Priority order affects scheduling only, never which rows are reported.

### 6.1 General rule: remove information, not capacity
Every variant keeps the same tensor shapes downstream of the change wherever possible, so the comparison measures the
component, not a change in model size. Each variant's `experiment.json` records its parameter count.

### 6.2 A1 contract (P2)
- When `CROSS_ATTN=False`, compute `cross = torch.zeros_like(eta)`, still concatenate `[eta, cross]`, and keep
  `merge` = `Linear(2H, H)`.
- `T` (temperature) stays a parameter but receives zero gradient.
- Nothing else changes.
- This **replaces** the old behaviour, which shrank `merge` to `Linear(H, H)`. Record in the report that the earlier
  xla:default −0.138 used the old behaviour.

### 6.3 A2 contract (P2)
- When `SELF_ATTN=False`, `eta = s`. The SE module is not built, since SE gating has no shape effect; this removes
  ~16k parameters per block. Record the parameter count.
- Nothing else changes.

### 6.4 A3 contract (P2)
Add `USE_EDGES=True`. When False:
- keep the identical pruned node set, adjacency construction, and all static and configuration features;
- in `Block.forward`, replace each neighbour aggregate `nb` with `torch.zeros_like(...)` of the **same shape**;
- keep `f1`, `f2` and their shapes (f1 then receives zero gradient);
- don't change pooling, loss, sampling, preprocessing or hidden size.

### 6.5 A4 contract (P3)
Add `CAT_ENCODING="embedding"`. The default path must reproduce the current model exactly (same parameters, same
outputs for the same seed and inputs).

When `"numeric"`:
- **Input values:** take the original values in −1..5, **after** the padding policy (i.e. `code − 1` of the current
  codes), and scale them by `1/5`.
- **Projection:** one shared `nn.Linear(1, CAT_EMB)` with bias maps each scalar to 4 channels. It is used for **both**
  node-layout slots (6 per node) and configuration slots (18 per configurable node).
- **Non-configurable nodes:** their configuration part stays the **exact zero vector** used today. Only real
  configuration values go through the projection.
- **Unchanged:** all downstream dimensions, opcode encoding, numeric node-feature normalisation and `ADD_CFG_FLAG`.
- **Label in the report:** "categorical encoding (configs + layout) → numeric".
- **Optional A4b** (configs only) may be added later as a separate row. It is not required.

### 6.6 A5 and A6 contracts (P3)
- A5: `INST_NORM=False` → identity in place of instance norm. Nothing else changes.
- A6: `LAYOUT_PAD_FIX=False` → padding slots keep the raw value 0 (which collides with real dimension 0). Embeddings
  stay on, and nothing else changes.

### 6.7 Modules allowed to have zero gradient (used by the quick check)
| Variant | Expected zero-gradient parameters | Must be non-zero |
|---|---|---|
| a0_* | none | all modules |
| a1_no_cross | `blocks.*.T` | everything else |
| a2_no_se | (SE not built) | everything else |
| a3_no_edges | `blocks.*.f1.*` | everything else |
| a4_numeric | `cat.*` (embedding unused) | `num_proj.*` and everything else |
| a5_no_instnorm | (norm not built) | everything else |
| a6_no_padfix | none | all modules |

Embedding *rows* for codes that never occur in a batch may be zero. The check is per module, not per row.

---

## 7. Code ownership: skeleton first, then marked regions

All three people edit `tpu_nlp.py`. To avoid merge conflicts, **Person 1 first publishes a skeleton (v0)** that already
contains every shared piece. Persons 2 and 3 edit **only** inside their marked regions.

### 7.1 Skeleton v0 (Person 1, before anyone else edits)
Must contain:
1. **Seed split:** `DATA_SEED` is used by `make_folds`, the `MAX_CONFIGS` sample and evaluation-row selection.
   `TRAIN_SEED` is used by `set_seed`, model init and the per-epoch RNGs. Remove every other use of `SEED`.
2. **Variant presets**, applied right after `--set` parsing:
   ```python
   VARIANT = "a0_full"
   VARIANTS = {
       "a0_full":        {},
       "a0_seed1":       {"TRAIN_SEED": 1},
       "a0_seed2":       {"TRAIN_SEED": 2},
       "a1_no_cross":    {"CROSS_ATTN": False},
       "a2_no_se":       {"SELF_ATTN": False},
       "a3_no_edges":    {"USE_EDGES": False},
       "a4_numeric":     {"CAT_ENCODING": "numeric"},
       "a5_no_instnorm": {"INST_NORM": False},
       "a6_no_padfix":   {"LAYOUT_PAD_FIX": False},
   }
   ZERO_GRAD_OK = {"a1_no_cross": ["T"], "a3_no_edges": ["f1"], "a4_numeric": ["cat."]}   # section 6.7
   ```
3. **Validator:** after parsing, effective settings = defaults + `VARIANTS[VARIANT]`.
   - **Refuse to run** if any other setting was overridden. The only exception is `--hours`, which is an argument,
     not a setting.
   - **Refuse an unknown `VARIANT`.**
4. **Output folder after parsing:**
   - `OUT = BASE / f"out_{VARIANT}"`, created with `mkdir(parents=True, exist_ok=True)`.
   - **Refuse to start** if `OUT/experiment.json` exists with a different `source_hash`.
5. **Hashes** (sha256, printed by every stage and stored in `experiment.json`):

   | Hash | What it covers |
   |---|---|
   | `source_hash` | the bytes of `tpu_nlp.py` |
   | `data_hash` | the sorted list of `split/filename:size` for train/valid/test |
   | `fold_hash` | the sorted list of `graph_name:fold` |
   | `eval_hash` | per-graph VAL (1,000) and FINAL (3,000) row indices, computed after loading; train stage only |

6. **Recording settings:** write `experiment.json` at train start. Fields:
   - `variant`, `reference` ("a0_full"), `collection`;
   - `data_seed`, `train_seed`;
   - all four hashes;
   - the command line;
   - `changed_settings`, `all_effective_settings`;
   - `param_count`, `zero_grad_ok`.
7. **Last-epoch evaluation:** at the end of each fold, evaluate the last-epoch model with the same final protocol (3,000
   rows, 10 TTA) **in addition to** the best checkpoint. Store `per_graph` (best) and `per_graph_last` in
   `done_foldK.json`.
8. **`--stage rescore`:** loads `out_<VARIANT>/model_foldK.pt` and re-evaluates held-out graphs with other `FINAL_TTA`
   / `EVAL_CHUNK` values. These overrides are allowed **only** in this stage. Results go to
   `out_<VARIANT>/rescore_*.json`.
9. **Check stage additions:** `--stage check` prints:
   - `VARIANT`, `OUT`, the effective-setting diff vs A0, `param_count`;
   - `source_hash`, `data_hash`, `fold_hash`;
   - forward finiteness, the config-order assertion, and a gradient check using `ZERO_GRAD_OK`.

   It ends with `CHECK OK`.
10. **New settings with defaults that don't change anything:** `USE_EDGES=True`, `CAT_ENCODING="embedding"`. The code
    reads them but does nothing yet.
11. **Marked regions,** the only places Persons 2 and 3 may edit:
    ```python
    # >>> P2 REGION A1/A3: Block.forward (cross zero-fill, neighbour zero-fill) >>>
    ...
    # <<< P2 REGION <<<

    # >>> P3 REGION A4: TGraphModel.__init__ / forward (numeric encoding, num_proj) >>>
    ...
    # <<< P3 REGION <<<
    ```
12. **Job scripts:**
    - **`run_variant.sh <VARIANT>`:** submits the 2 fold lanes with `EXTRA="--set VARIANT=<VARIANT>"` and job name
      `ab_<VARIANT>_f<FOLD>`, so logs are `logs/ab_<VARIANT>_f<FOLD>_<jobid>.out`.
    - **`train_fold.sh`:** keeps passing `EXTRA` through resubmits, and keeps the job name.
    - **`check_variant.sh <VARIANT>`:** runs the interactive quick check via `srun`.
    - **`status.sh <VARIANT>`:** shows the queue plus finished folds for that variant.
13. **The package also contains** `setup_env.sh`, `ablation_table.py` (section 12) and this document.

Person 1 publishes skeleton v0 as a zip plus its `source_hash`.

### 7.2 Persons 2 and 3 (in parallel, on top of skeleton v0)
- Edit **only** your marked region. If something outside your region seems to need changing, ask Person 1; don't edit
  it yourself.
- Run `check_variant.sh` for your variants **and** for `a0_full` on your patched copy. `a0_full` must still pass
  unchanged.
- Send Person 1: the region diff, the check output, and the parameter counts.
- **These checks are for development only.** They don't count as the gate; only checks on the frozen hash count
  (section 8).

### 7.3 Freeze (Person 1)
1. Paste the two regions into skeleton v0 to get **frozen v1**.
2. Run `check_variant.sh` for **all 9 variant names**. Each must pass, with:
   - an identical `fold_hash` and `data_hash` across variants;
   - an effective-setting diff of exactly the preset keys;
   - `a0_full` outputs identical to skeleton v0 for the same seed and input.
3. Publish: `frozen_v1.zip`, `source_hash`, `data_hash`, `fold_hash`, the approved command list, and the check logs.
4. **After the freeze, nobody edits the source.** If a real bug is found:
   - stop all variants;
   - Person 1 fixes it centrally and publishes v2;
   - **every** affected output is invalidated and rerun, including A0.

---

## 8. Cluster accounts and setup (everyone)

**Each person runs on their own TC1 account.**
- **QoS limit:** `normal` allows about 2 GPU jobs per user. Person 1 confirms whether this is a running limit or a
  submit limit (`sacctmgr show qos normal format=name,maxjobspu,maxsubmitpu`).
- **One variant at a time per person:** `run_variant.sh` uses 2 jobs. Start the next variant only after `status.sh`
  shows 5/5 folds done for the current one.

**Setup checklist** (each person, while the code work is in progress):
1. Upload `frozen_v1.zip` (when published) and unzip it to `~/tpu_ablation/`. Run `sed -i 's/\r$//' *.sh`.
2. Upload the data: `~/tpu_ablation/data/npz/layout/nlp/default/{train,valid,test}/*.npz` and
   `~/tpu_ablation/data/sample_submission.csv`.
3. Environment: run `bash setup_env.sh` once (ends with `ENV OK`) if `~/tpu_nlp/activate_env.sh` doesn't exist yet.
4. Run `bash check_variant.sh a0_full`. The printed `source_hash`, `data_hash` and `fold_hash` must equal Person 1's
   published values. **If any hash differs, stop and tell Person 1** (wrong file, partial upload, or edited source).
5. Run `bash check_variant.sh <each of your variants>`: `CHECK OK`, with the diff showing only the preset key.

**Submit:**
```bash
cd ~/tpu_ablation && bash run_variant.sh a3_no_edges
bash status.sh a3_no_edges
```

---

## 9. Roles

### Person 1: protocol, skeleton, freeze, A0 × 3 seeds, C-series, analysis
1. Build and publish skeleton v0 (section 7.1).
2. Merge the regions, freeze v1, and publish the hashes and commands (section 7.3).
3. Run `a0_full`, `a0_seed1`, `a0_seed2` (≈ 11.25 GPU-h).
4. C-series rescoring of `a0_full` checkpoints:
   - C1: `FINAL_TTA` 1 vs 10;
   - C2: `EVAL_CHUNK` 32 / 64 / 128.
5. Collect all returned results and produce the analysis (section 12).

Person 1 must not:
- change the architecture based on A-series results;
- change folds, evaluation rows, data seed, epochs or protocol between variants;
- exclude a result;
- call C1/C2 component ablations.

### Person 2: architecture (A3 → A1 → A2)
Implements the P2 region (A1 zero-fill, A3 `USE_EDGES`) and runs `a3_no_edges`, `a1_no_cross`, `a2_no_se` from frozen
v1 (≈ 11.25 GPU-h).

Person 2 must not:
- touch data preparation, encoding, folds, seeds, epochs or evaluation;
- add "helpful" extra changes;
- run from an unfrozen copy;
- drop a result that contradicts expectations.

### Person 3: features (A4 → A5 → A6)
Implements the P3 region (A4 `CAT_ENCODING`) and runs `a4_numeric`, `a5_no_instnorm`, `a6_no_padfix` from frozen v1
(≈ 11.25 GPU-h).

Person 3 must not:
- touch connectivity, attention, folds, seeds, epochs or evaluation;
- combine numeric encoding with another change;
- run from an unfrozen copy;
- drop a result.

### Timeline and dependencies
```text
Day 1   P1: skeleton v0 published (zip + source_hash)
        P2, P3: account setup, data upload, env (section 8 steps 1-3 using skeleton v0)
Day 1-2 P2: P2 region + checks  |  P3: P3 region + checks          (parallel)
Day 2   P1: merge -> frozen v1, all 9 checks, publish hashes + commands
Day 2-4 P1: a0_full -> a0_seed1 -> a0_seed2
        P2: a3_no_edges -> a1_no_cross -> a2_no_se
        P3: a4_numeric -> a5_no_instnorm -> a6_no_padfix
        (each variant ≈ 2.3 h wall time on 2 GPUs; three variants ≈ 7 h per person)
Day 4-5 P1: C-series rescoring, collection, analysis, tables
```

**Total training:** 9 runs × 5 folds × ~0.75 h ≈ **34 GPU-hours**. That's ≈ 7–8 h of wall time if all three accounts
run in parallel with 2 GPUs each.

---

## 10. Returning results

When a variant shows 5/5 folds done:
```bash
cd ~/tpu_ablation && zip -r ~/result_<VARIANT>.zip out_<VARIANT> logs/ab_<VARIANT>_*
```
- **Upload:** `result_<VARIANT>.zip` goes to the shared team folder `ablation_results/` (agree on one Google Drive or
  OneDrive folder).
- **Post a status message:**
  ```text
  Variant:            a3_no_edges
  Account:            <username>
  source_hash:        <first 12 chars>
  fold_hash / data_hash: <first 12 chars each>
  Job IDs:            ...
  Folds done:         5/5
  Problems/warnings:  (OOM warnings in .err are normal; anything else here)
  ```
- **Nothing is deleted, filtered or rerun** without telling Person 1.

---

## 11. SLURM notes
- Partition `UGGPU-TC1`, QoS `normal`, V100 32 GB, 6 h wall limit. Training exits with code 3 near the limit, and
  `train_fold.sh` resubmits the same fold, which resumes from `state_foldK.pt`.
- `EXTRA` is passed through `sbatch --export=...,EXTRA="$EXTRA"`. That list is comma-separated, so **never put a comma
  inside `EXTRA`**. With presets, `EXTRA` is only `--set VARIANT=<name>`.
- `CUDACachingAllocator ... OOM` warnings in `.err` files are expected: the code retries with fewer configs. A Python
  traceback is not expected.

---

## 12. Statistical analysis (`ablation_table.py`, Person 1)

**Pre-check:** refuse to compare two variants unless their `data_hash`, `fold_hash`, `eval_hash` and `source_hash` match.

For every held-out graph g and variant v: `Δ_g = τ_v,g − τ_A0,g` (`a0_full`).

**Report per variant:**
- mean τ;
- mean and median paired Δ;
- 95% CI of the mean Δ from a **family-cluster bootstrap** (resample model families, keep all their graphs; 10,000
  resamples). This is the primary interval.
- a graph-level bootstrap CI (secondary);
- a Wilcoxon signed-rank p-value (secondary, labelled as such);
- better / worse / tied counts (tie = |Δ| < 1e-4);
- the same Δ and CI computed on `per_graph_last` (last-epoch robustness);
- best epoch per fold, parameter count, runtime, effective configs per step.

**Seed band (from A0′, A0″):**
- Compute the paired Δ of `a0_seed1` and `a0_seed2` against `a0_full` with the same tool.
- **Seed band** = the larger of the two |mean Δ|, and the widest of their CIs.

**Interpretation, fixed before any A-result is seen:**

| Label | Rule |
|---|---|
| **Meaningful** | family-bootstrap CI excludes 0 **and** \|Δ\| > 2 × seed band |
| **Modest** | CI excludes 0, \|Δ\| between 1× and 2× the seed band |
| **Not distinguishable from seed noise** | otherwise. Report it as such; don't call it "no effect" |

These labels describe evidence; they are never criteria for choosing a new model.

**Final table template** (never fill a cell with expected or paper numbers):

| ID | Variant | Mean τ | Paired Δ vs A0 | 95% family CI | Better / worse / tied | Last-epoch Δ | Params | Label |
|---|---|---:|---:|---|---|---:|---:|---|
| A0 | Full (seed 42) | | – | – | – | – | | |
| A0′/A0″ | Seed 1 / 2 | | | | | | | seed band |
| A1 | No cross-config attention | | | | | | | |
| A2 | No SE attention | | | | | | | |
| A3 | No graph edges | | | | | | | |
| A4 | Numeric encoding (configs + layout) | | | | | | | |
| A5 | No instance norm | | | | | | | |
| A6 | No padding fix | | | | | | | |

---

## 13. After A0–A6
- **C-series (inference sensitivity, A0 checkpoints only, no retraining):**
  - C1: `FINAL_TTA` 1 vs 10;
  - C2: `EVAL_CHUNK` 32 / 64 / 128;
  - C3: single fold vs 4-fold ensemble vs full-data model. CV can't measure C3; it needs Kaggle submissions that
    differ only in this collection's rows, or a nested design. Only run it with one of those.
- **B-series (design sensitivity, only after A0–A6 are reviewed; predeclare the hypothesis and values):**

  | ID | Change |
  |---|---|
  | B1 | `DEDUP=False` |
  | B2 | `PRUNE_HOPS=0` or 2 (watch memory; record configs/step) |
  | B3 | fewer configs per step |
  | B4 | `ADJ_MODE="sym"` |
  | B5 | `ADD_CFG_FLAG=False` |
  | B6 | `MAX_CONFIGS` |
  | B7 | `EPOCHS` |
  | B8 | ListMLE / MSE loss |

  Each new B variant is a new `VARIANTS` entry added in a new frozen version, with a new A0 if the source hash changes.
- **Cross-collection:** repeat the 2–3 strongest findings on `layout:xla:random` (fewer graphs, more noise).
- **Optional incremental ladder:** 4–5 rungs from a TpuGraphs-like model to the full model, labelled incremental
  analysis, with the addition order stated.

---

## 14. Definition of done
1. All A-series and seed runs used **one** frozen source hash, one data hash, one fold hash, one eval hash.
2. All 5 folds finished for all 9 variant names.
3. Every output folder has a complete `experiment.json`.
4. Every held-out graph has best-epoch and last-epoch τ for every variant.
5. Family- and graph-bootstrap summaries exist, plus the seed band.
6. No result is excluded for being weak or unexpected.
7. The report distinguishes our grouped CV from TGraph's protocol, and notes that A1's implementation (zero-fill)
   differs from the earlier xla:default run.
8. C-series results are labelled inference sensitivity.
9. Unrun experiments are marked "planned", never reported as findings.

---

## 15. Copy-paste prompts for each teammate's AI

### Common instruction (prepend to every prompt)
```text
Read TPUGRAPHS_ABLATION_TEAM_HANDOFF_v2.md completely before acting; it is the current plan.
Do not run training experiments or invent results; the human runs jobs on the TC1 SLURM cluster.
Edit only what your role owns (Person 2/3: only your marked region). Preserve all A0 defaults.
If the document and the actual source disagree, stop and report the conflict before editing.
Give code, the exact commands to run, and what the expected check output should look like.
```

### Person 1
```text
You are the protocol owner. Build skeleton v0 exactly as in section 7.1 from the existing layout:nlp:default
tpu_nlp.py: split SEED into DATA_SEED/TRAIN_SEED, add VARIANT presets + validator, output isolation after --set,
four hashes, experiment.json, last-epoch final evaluation, --stage rescore, the extended check stage with the
zero-gradient table, placeholder USE_EDGES/CAT_ENCODING flags, marked P2/P3 regions, and the job scripts
run_variant.sh / check_variant.sh / status.sh with per-variant job names. Set EVAL_CHUNK=64 and
CONFIGS_PER_GRAPH=64 as defaults. Do not change the architecture. Show a diff against the original file and the
check commands. Later: write ablation_table.py as in section 12.
```

### Person 2
```text
You own A1, A2, A3. Starting from skeleton v0, edit ONLY the "P2 REGION" in Block.forward:
(1) CROSS_ATTN=False -> cross = zeros_like(eta), keep concat and merge Linear(2H,H);
(2) USE_EDGES=False -> each neighbour aggregate replaced by zeros of the same shape, f1/f2 unchanged.
Verify SELF_ATTN=False only removes SE. Provide the region diff and check commands for a0_full, a1_no_cross,
a2_no_se, a3_no_edges. After the freeze, give the run order a3 -> a1 -> a2 using run_variant.sh.
```

### Person 3
```text
You own A4, A5, A6. Starting from skeleton v0, edit ONLY the "P3 REGION" in TGraphModel: add CAT_ENCODING.
"embedding" must reproduce the current model exactly. "numeric": values -1..5 after padding policy, scaled by 1/5,
one shared nn.Linear(1, CAT_EMB) with bias for both layout slots and config slots; non-configurable nodes keep the
exact zero config vector; all downstream sizes unchanged. Verify INST_NORM and LAYOUT_PAD_FIX only change their
own behaviour. Provide the region diff and check commands for a0_full, a4_numeric, a5_no_instnorm, a6_no_padfix.
After the freeze, give the run order a4 -> a5 -> a6 using run_variant.sh.
```

---

## 16. Sources
- TpuGraphs: Phothilimthana et al., NeurIPS 2023 Datasets & Benchmarks. https://arxiv.org/abs/2308.13490
- TGraph: Khizbullin et al., "Graph neural networks with configuration cross-attention for tensor compilers".
  https://arxiv.org/abs/2405.16623 (Frontiers in AI 2025, https://doi.org/10.3389/frai.2025.1605539)
- Background context file: `TPUGRAPHS_ABLATION_CONTEXT.md` (attach it alongside this document if the AI needs the
  TGraph vs TpuGraphs comparison).
