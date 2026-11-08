# TpuGraphs TGraph Ablation Study: Team Handoff v3.2

> Historical execution plan, preserved for the frozen-v2 protocol. All eight
> mandatory runs are complete as of the 2026-11-09 main consolidation. Current
> results and report status are in `results/README.md` and
> `../report/report_handoff.md`. No new training or phase restart is requested.

**Status:** execution plan for the ablation phase, amended 2026-11-04 to remove A3. **This amended v3.2 is the authoritative plan; do not use the reviewed v3.3 draft. This file replaces v1, v2, v3 and v3.1.**
**Audience:** three teammates and the AI assistants helping them.
**Primary collection:** `layout:nlp:default`
**Main study:** reference A0 and leave-one-out ablations A1, A2, A4, A5, A6, plus a seed-noise reference (A0 × 3 seeds).

> Give this entire document to each teammate's AI before asking it to edit code or prepare jobs. The AI must read it
> fully. Humans run experiments on the TC1 SLURM cluster. The AI writes and reviews code, job scripts, checks and
> analysis tools. **The AI must not invent experimental results.** If the document and the actual source disagree, the
> AI must stop and report the conflict before editing.

---

## 0. What changed from v1 (for reviewers)

| # | Change | Why |
|---|---|---|
| 1 | Seeds split into `DATA_SEED` (folds, config cap, evaluation rows) and `TRAIN_SEED` (model init, sampling) | In the old code, `SEED` also drives the fold tie-break and the 10k config sample. Changing it for seed runs would silently change folds and evaluation rows. |
| 2 | A0 runs with **3 training seeds** from the start | Measures run-to-run noise, which is the yardstick for interpreting effects. |
| 3 | A0 is always **rerun from the frozen source** | Avoids a long audit of the old 0.558 run. The old run remains a reference only. |
| 4 | Variants defined once in a `VARIANTS` preset table; `--set VARIANT=x` applies the flags | The folder name and the actual change can never disagree. |
| 5 | `EVAL_CHUNK=64`, `CONFIGS_PER_GRAPH=64` written as defaults in the frozen source | No command has to remember an override. |
| 6 | A1 (no cross-attention) **keeps tensor shapes** (zero-fill) | Same rule as A4: remove information, not capacity. |
| 7 | A4 rule for non-configurable nodes + label "configs + layout" | The projection bias would otherwise change non-configurable nodes as well. |
| 8 | Per-variant list of modules allowed to get zero gradient | The gradient check would otherwise fail on correct code. |
| 9 | Skeleton-first workflow with marked edit regions | Persons 2 and 3 never edit the same lines as Person 1 or each other. |
| 10 | Own cluster account per person + setup checklist + hash checks | Avoids the 2-job limit collision; proves everyone runs the same code on the same data. |
| 11 | Unique job and log names per variant | Logs from different variants can't be confused. |
| 12 | Last-epoch model also gets a final evaluation | The "last-epoch delta" column becomes a like-for-like number. |
| 13 | Fixed result-return format and location | Person 1 can aggregate without chasing files. |
| 14 | Section 16 references to private local files removed | Teammates don't have them. |

**v3 corrections (after review of v2):**

| # | Change | Why |
|---|---|---|
| 15 | Evaluation-row rule written out exactly; actual row indices saved in `evaluation_manifest.npz`, shipped in the frozen package | A hash alone can't be audited or used for rescoring |
| 16 | `Block.__init__` builds `merge = Linear(2H, H)` unconditionally (skeleton, Person 1) | Otherwise A1's zero-fill causes a dimension mismatch; `__init__` is outside Person 2's region |
| 17 | Output-folder reuse refused if **any** identity field differs, not only `source_hash` | A folder made with other data, folds or settings could otherwise be reused |
| 18 | `package_results.sh` ships results, logs, manifests and best checkpoints; **no** resume/optimizer states | Keeps the shared folder small (~20 MB per variant) |
| 19 | Seed runs reported descriptively (all 3 pairwise differences, per-graph spread); no hard "2× seed band" rule | Two comparisons can't define a reliable threshold |
| 20 | Runtime estimates conditional on the confirmed number of running GPUs; **1 running GPU per account is the planning case** | Past fold jobs on TC1 ran strictly one after another (section 8) |
| 21 | `data_hash` renamed `data_manifest_hash`; skeleton-vs-frozen A0 equality uses `allclose` with stated tolerances; total and effective trainable parameter counts; Wilcoxon on family-aggregated differences | Precision of wording and statistics |

**v3.1 clarifications (after review of v3):**

| # | Change | Why |
|---|---|---|
| 22 | Evaluation rule described as "follows the TpuGraphs runtime-stratified principle", with the two differences stated | Our pool is capped at 10k configs and the final evaluation uses 3,000 rows, so it isn't identical to the paper |
| 23 | Rescore has its own identity rule: only `EVAL_CHUNK` / `FINAL_TTA` may differ; output file names encode them; `experiment.json` is never modified | The normal reuse check would otherwise block every rescore |
| 24 | `experiment.json` is written once by a `prepare` stage in `run_variant.sh`, before any fold job. Fold jobs only validate it, and write their own `runs/foldK_<jobid>.json` | Two fold lanes starting together would otherwise race to write the same file |
| 25 | TTA permutations fixed by `(DATA_SEED, stable_id(graph), permutation_index)`, independent of `TRAIN_SEED`, and recorded | With cross-attention, the list composition affects scores, so permutations must be identical across variants and seeds |
| 26 | Parameter accounting is structural: total + an explicit list of structurally inactive tensors **and tensor slices**, with effective = total − inactive. The gradient check verifies those exact slices. | A module-level check misses e.g. the zero-gradient half of `merge.weight` in A1 |

**v3.2 corrections (after review of v3.1):**

| # | Change | Why |
|---|---|---|
| 27 | `f_out.bias` is listed as structurally inactive in **every** variant, A0 included. The architecture is unchanged. | The pairwise loss only sees score differences, (sᵢ+b) − (sⱼ+b) = sᵢ − sⱼ, so the output bias always gets exactly zero gradient. Without this, A0's gradient check fails. |
| 28 | Seed-repeat presets `<variant>_seed1` / `_seed2` exist for each retained ablation in the frozen source (generated, not typed). They're **optional to run**. | Otherwise a later rerun of an inconclusive variant would need a new source hash, which the analysis refuses to compare |
| 29 | `fold_manifest.csv` (graph, family, fold) ships with the package. `fold_hash` = its sha256, and the family label is also stored in `evaluation_manifest.npz`. | The family bootstrap and family-level Wilcoxon test must use the exact `family()` mapping that built the folds |
| 30 | Structural gradient checks use explicit numerical tolerances, printed in the check output | A mathematically zero GPU reduction, especially `f_out.bias`, may contain negligible floating-point residue |
| 31 | Result archives include both `evaluation_manifest.npz` and `fold_manifest.csv` | Every returned archive must independently contain the exact evaluation rows, families and folds needed for analysis |
| 32 | Full GPU checks cover the 8 mandatory variants plus 2 representative optional repeats; all 18 presets receive CPU identity validation | Optional repeats use the same architecture paths, so 18 full GPU checks would add hours without materially increasing coverage |
| 33 | One consolidated phase-by-phase input/output contract is included after the timeline | Every teammate and AI can see exactly what must be received, returned and verified at each handoff |
| 34 | The verified historical handoff archive is stored through Git LFS, with retrieval, checksum and extraction instructions | The plan alone is not an executable handoff; Person 1 also needs the exact historical NLP-default source and metadata |
| 35 | Historical NLP-default `EVAL_CHUNK` corrected to 64 in the source itself, not a 128 default plus override | Direct inspection of the archived source and its SHA-256 manifest settled the earlier uncertainty |

### Scope amendment (2026-11-04): A3 removed

The current study omits A3 (no graph edges). Message passing stays enabled. This amendment preserves the v3.2 numerical tolerances, historical-source verification, two-manifest packaging and phase-by-phase input/output contract. The retained study has **8 mandatory runs**, **18 presets**, and **10 full GPU freeze checks** (8 mandatory plus `a1_no_cross_seed1` and `a4_numeric_seed1`); all 18 presets receive CPU identity validation.

**Transition from completed work:** Person 2 completed A0/A1/A2/A3 development checks under the earlier v3.2 scope. Preserve `person2_phase1_handoff_v2.tar.gz` and its original source hash and logs. That archive is historical development evidence; its A3 check is not a mandatory study result. A1/A2 work remains usable, but the revised merged source must pass the freeze checks before official training.

**Release target:** `frozen_v1.zip` already exists with A3 and must be preserved. The amended study requires a new `frozen_v2.zip`; its checksum is published only after validation.

**Person 1 owns the protocol migration:** remove `USE_EDGES`, the `a3_*` presets and A3 inactive-parameter entries from the integration source; make neighbour aggregation unconditional; update `identity_all.sh`, `ablation_table.py`, release/check instructions and package documentation to the retained variants. In particular, analysis must require eight result archives rather than nine. These edits include shared code outside the P2 region, so Persons 2/3 must not perform them independently. Publish a new immutable package with its archive SHA-256 and source hash; retain the old packages. Verify the existing data/fold/evaluation identities and preserve them when unchanged. Run A0 equivalence against published skeleton v0.2 and the revised freeze checks. Do not restart completed skeleton work or regenerate unchanged manifests merely because A3 was removed.

---

## Current execution status (2026-11-05)

Frozen v2 is published. Person 2 passed Phase 3 preflight and completed Phase 4 training for both assigned variants (A1 and A2, 5/5 folds each). Both result ZIPs have been downloaded to their Mac. Phase 5 remains open until Person 1 receives and validates both archives. This status entry updates the repository handoff only; the immutable `frozen_v2.zip`, its embedded document and its release checksum remain unchanged.

| Person / account | Phase 3 status | Evidence / next action |
|---|---|---|
| P2 / `vanthang001` | **PASSED; Phase 4 complete** | A0/A1/A2 preflight jobs 72204/72205/72206 passed. A1 and A2 each finished 5/5 training folds; result ZIPs downloaded. Next: Person 1 receives and validates both archives. |
| P1 | Not confirmed in this status record | Record own-account preflight and confirm the team gate. Release validation evidence is recorded separately in `ablation/PROGRESS.md`. |
| P3 | Not confirmed in this status record | Record own-account preflight on frozen v2 and report to Person 1. |

### Person 2 preflight record

- Package: `frozen_v2.zip`; SHA-256 `fa91d6d9a56427b54b60e5b85a0f7cf75457814c60bc9b38bd9b69216ef43931`.
- Account: `vanthang001`; directory: `/tc1home/UG/vanthang001/person2_phase3/tpu_ablation`.
- Archive checksum matched and all 38 entries in `RELEASE_SHA256.txt` passed.
- Environment: Python 3.11.14, Torch 2.14.1+cu126 / CUDA 12.6; all 36 locked package checks passed (`ENV OK`); Tesla V100-PCIE-32GB.
- All four identities below matched the release in all three checks.
- Warnings: none reported in these preflight checks. Subsequent official training completion is recorded below.

| Identity | Verified value |
|---|---|
| `source_hash` | `b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3` |
| `data_manifest_hash` | `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9` |
| `fold_hash` | `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d` |
| `eval_hash` | `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a` |

| Variant | Job | Total / effective parameters (per-fold identity) | Result | Log under `logs/` |
|---|---:|---:|---|---|
| `a0_full` | 72204 | 795999 / 795998 | CHECK OK | `check_a0_full_20261104_165520.log` |
| `a1_no_cross` | 72205 | 795999 / 664924 | CHECK OK | `check_a1_no_cross_20261104_165616.log` |
| `a2_no_se` | 72206 | 762655 / 762654 | CHECK OK | `check_a2_no_se_20261104_165654.log` |

Evidence reviewed: Person 2's terminal output, including wrapper success for all three checks. The full preflight logs remain on their TC1 account; their archive has not yet been verified in this repository. Preserve them for the handoff. These quick checks are preflight evidence, not five-fold ablation results.

### Person 2 training and result-return record (2026-11-05)

| Variant | Phase 4 | Packaging / local transfer | Cluster evidence |
|---|---|---|---|
| `a1_no_cross` | **Complete: 5/5 folds** | Packaging succeeded (about 20 MB); downloaded to `~/Downloads/result_a1_no_cross.zip`; local SHA-256 matches the cluster packaging output | Initial submission 72208; fold-3 log `ab_a1_no_cross_f3_72249.out`; fold-4 log `ab_a1_no_cross_f4_72258.out`; status lists completed folds 0–4 |
| `a2_no_se` | **Complete: 5/5 folds** | Downloaded to `~/Downloads/result_a2_no_se.zip` (about 19 MB); local checksum recorded; cluster packaging checksum comparison is not yet confirmed in this record | Fold-3 log `ab_a2_no_se_f3_72278.out`; fold-4 log `ab_a2_no_se_f4_72286.out`; status lists completed folds 0–4 |

| Result archive | SHA-256 of downloaded file |
|---|---|
| `result_a1_no_cross.zip` | `a6e03cc706252d1d1a83b1255fc615512bbc8f1236dbf2f4a0de7bdff0f167b2` |
| `result_a2_no_se.zip` | `b871c7c609c4ae8c69fb533817768102180956fd9f1d14f4c380403a5e43752c` |

**Repository handoff:** both original ZIPs are stored at `ablation/results/result_a1_no_cross.zip` and `ablation/results/result_a2_no_se.zip` as regular Git files. Person 1 can retrieve them by pulling the `ablation` branch; no LFS step is required for these archives. Run `cd ablation/results && sha256sum -c SHA256SUMS` (macOS: `shasum -a 256 -c SHA256SUMS`). See `ablation/results/README.md` for the validation and acceptance record.

The downloaded checksums above were verified locally. A1 packaging printed all four identities matching frozen v2. Independent local validation of both ZIPs passed: ZIP integrity, all internal manifest sizes/checksums, packaged source/manifests, intended variant changes, five done-fold records, 218 unique held-out graphs and matching best/last-epoch graph sets. Person 1's receipt/acceptance and common comparative analysis remain pending. No complete-study effect or aggregate score is inferred from the displayed fold logs.

**Next for Phase 5:** confirm A2's checksum against the cluster copy, transfer both ZIPs and their checksums to Person 1, and obtain confirmation that source/data/fold/evaluation identities, each archive manifest and all five folds are valid. Retain the result folders, best checkpoints and resume states on TC1 until Person 1 confirms the handoff. Person 2's Phase 5 closes only after that acceptance; Phase 6 analysis belongs to Person 1. Other teammates' progress is not established by this P2 update.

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
- **Never change A0** after seeing results from the retained ablations.
- **B-series studies** (training length, configs per step, config cap) are later, predeclared *design-sensitivity*
  experiments. They aren't tuning, and they aren't part of the retained A-series.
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
CAT_ENCODING="embedding"
GPU_MEM_FRACTION=0.6  USE_AMP=False  GRAD_CKPT=True
LR=1e-3  WEIGHT_DECAY=1e-5  WARMUP_FRAC=0.05  LR_MIN_FRAC=0.05  CLIP_NORM=1.0
```

**Things to check when building the frozen source:**
- **`EVAL_CHUNK`:** the verified historical `layout_nlp_default/tpu_nlp.py` has `EVAL_CHUNK = 64` directly in the
  source. The earlier statement that it defaulted to 128 and used an override was incorrect. **The frozen source must
  also have 64 as the default.**
- **`GPU_MEM_FRACTION`:** it controls how many configs per step large graphs get (via the `Sizer`), so it is a
  training setting, not an operational one. It must not be overridden.

---

## 5. Evidence already obtained (context, not A-series results)

| Collection | Mean graph-level CV τ |
|---|---:|
| nlp:random | 0.911 |
| nlp:default (old run, source default eval chunk 64) | 0.557888 |
| xla:random | 0.429 |
| xla:default, eval chunk 128 | 0.332 |
| xla:default, eval chunk 64 | 0.394 |

Earlier xla:default findings:
- **Rescoring at chunk 64 instead of 128:** +0.025, with 61/68 graphs improved.
- **Removing cross-attention:** −0.138, with 56/68 graphs worse. That run used the *old* `CROSS_ATTN=False`, which also
  **shrinks the merge layer**, so it isn't the same implementation as A1 here. It is ~5× TGraph's published −0.027, so
  treat it as unconfirmed until A1 runs.

### Historical reference archive (required input for Person 1)

The private repository stores the immutable historical handoff as a Git LFS object:

```text
outputs/teammate_handoff_20261024.tar.gz
```

It contains the old NLP-default code, logs, five `done_fold*.json` files, histories, five best checkpoints, the exact
environment freeze, an overall results summary and an internal SHA-256 manifest. It also contains the other four
collection handoffs, but only `layout_nlp_default/` is required to establish the A0 starting implementation here.

**Retrieve and verify from the repository root:**

```bash
git lfs install
git lfs pull --include="outputs/teammate_handoff_20261024.tar.gz"
shasum -a 256 outputs/teammate_handoff_20261024.tar.gz
```

Expected archive SHA-256:

```text
355f3618798c39e22ba52ad295e7f90ab521ff10fb4e3e53148a71c83c12a9ad
```

**Extract locally (the destination remains Git-ignored):**

```bash
mkdir -p outputs/historical_reference
tar -xzf outputs/teammate_handoff_20261024.tar.gz -C outputs/historical_reference
```

The required reference source is then:

```text
outputs/historical_reference/teammate_handoff_20261024/layout_nlp_default/tpu_nlp.py
```

Verified historical facts:

| Item | Value |
|---|---|
| Historical source SHA-256 | `1707c7c4b3926f1689de4d6145ca8b9ca8dbc07ba8aac250aaf22ee054f6b1fe` |
| Collection | `layout:nlp:default` |
| `CONFIGS_PER_GRAPH` | 64 |
| `EVAL_CHUNK` | 64 (literal source default) |
| `FINAL_TTA` | 10 |
| Historical epochs | 100 |
| Held-out graphs | 218 |
| Historical mean graph-level CV τ | 0.557888134334493 |

**Person 1 must compare this exact source with the reconstructed skeleton before continuing.** Use it to establish the
historical A0 preprocessing, architecture and training behavior. The new protocol intentionally changes items such as
the seed split, immutable identities, saved evaluation rows and the frozen 50-epoch schedule; those planned changes are
not evidence that the historical source is wrong. Record the comparison and explain every difference outside the
planned protocol infrastructure.

The historical checkpoints and 0.557888 result are **reference/audit evidence only**. They are not reused as the new
A0 result: A0 must still be rerun from the final frozen ablation source.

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
| A4 | `a4_numeric` | `CAT_ENCODING="numeric"` | P3 | new |
| A5 | `a5_no_instnorm` | `INST_NORM=False` | P3 | existing switch |
| A6 | `a6_no_padfix` | `LAYOUT_PAD_FIX=False` | P3 | existing switch |

**Optional repeats:** each retained ablation also has `<name>_seed1` and `<name>_seed2` presets: the same change, with
`TRAIN_SEED` 1 or 2. They exist in the frozen source from the start but are run **only** for a variant found
inconclusive (section 12).

A0′ and A0″ are **not ablations**. They measure how much A0 itself moves when only the training seed changes. All six
A-rows (A0, A1, A2, A4, A5, A6) go in the main table. Priority order affects scheduling only, never which rows are reported.

### 6.1 General rule: remove information, not capacity
Every variant keeps the same tensor shapes downstream of the change wherever possible, so the comparison measures the
component, not a change in model size. Parameter accounting is **structural** (defined by the code, not measured from
gradients). Each variant's `experiment.json` records:
- **`param_count_total`:** all parameters that exist;
- **`inactive_params`:** the exact tensors **and tensor slices** that can never receive gradient in this variant
  (section 6.7), each with its element count;
- **`param_count_effective`** = total − sum of `inactive_params`.

The quick check then verifies, after one backward pass, that every listed inactive slice is zero within the explicit
numerical tolerance in section 6.7 and every other parameter module has a gradient above the active threshold.

### 6.2 A1 contract (P2)
- When `CROSS_ATTN=False`, compute `cross = torch.zeros_like(eta)` and still concatenate `[eta, cross]`.
- `merge` is always `Linear(2H, H)`. **Person 1's skeleton makes this unconditional in `Block.__init__`** (section 7.1
  item 11a). Person 2 only edits `forward`.
- `T` (temperature) stays a parameter but receives zero gradient. The second half of `merge.weight` (the columns that
  multiply `cross`) also always receives zero gradient. Both are listed as inactive in section 6.7.
- Nothing else changes.
- This **replaces** the old behaviour, which shrank `merge` to `Linear(H, H)`. Record in the report that the earlier
  xla:default −0.138 used the old behaviour.

### 6.3 A2 contract (P2)
- When `SELF_ATTN=False`, `eta = s`. The SE module is not built, since SE gating has no shape effect; this removes
  ~16k parameters per block. Record the parameter count.
- Nothing else changes.

### 6.4 Graph edges remain enabled
Message passing is retained in every model. A3 is outside the current study; preserve the existing IDs A4–A6.
Published edge-ablation findings are background evidence only, not measurements of our implementation.

### 6.5 A4 contract (P3)
Add `CAT_ENCODING="embedding"`. The default path must reproduce the current model exactly (same parameters, same
outputs for the same seed and inputs).

When `"numeric"`:
- **Input values:** take the original values in −1..5, **after** the padding policy (i.e. `code − 1` of the current
  codes), and scale them by `1/5`.
- **Projection:** one shared `nn.Linear(1, CAT_EMB)` with bias, named `num_proj`, maps each scalar to 4 channels.
  The same `num_proj` is used for **both** node-layout slots (6 per node) and configuration slots (18 per configurable
  node). It is **built only when `CAT_ENCODING == "numeric"`**, so A0 and all other variants have exactly the parameters
  they have today. In A4, the `cat` embedding still exists but receives no gradient.
- **Non-configurable nodes:** their configuration part stays the **exact zero vector** used today. Only real
  configuration values go through the projection.
- **Unchanged:** all downstream dimensions, opcode encoding, numeric node-feature normalisation and `ADD_CFG_FLAG`.
- **Label in the report:** "categorical encoding (configs + layout) → numeric".
- **Optional A4b** (configs only) may be added later as a separate row. It is not required.

### 6.6 A5 and A6 contracts (P3)
- A5: `INST_NORM=False` → identity in place of instance norm. Nothing else changes.
- A6: `LAYOUT_PAD_FIX=False` → padding slots keep the raw value 0 (which collides with real dimension 0). Embeddings
  stay on, and nothing else changes.

### 6.7 Structurally inactive parameters (accounting + quick check)
H = `HIDDEN` = 256, 2 blocks, `ADJ_MODE="sage_sum"` (one neighbour aggregate, so `f2` input = 2H).

The structural statements below are mathematically exact. The implementation uses tolerances because floating-point
GPU reductions can leave negligible numerical residue:

```python
INACTIVE_ATOL = 1e-7       # maximum absolute gradient allowed for an inactive tensor/slice
ACTIVE_MIN = 1e-10         # minimum absolute-gradient sum required for an active tensor/module
```

For an inactive tensor or slice, the check passes when its gradient is `None` or
`grad_slice.abs().max() <= INACTIVE_ATOL`. For an active tensor/module, its gradient must exist and
`grad_slice.abs().sum() > ACTIVE_MIN`. Both thresholds and the observed maxima/minima are printed by `--stage check`.

**Base, in every variant (A0 included): `f_out.bias`, 1 element.**
- **Why:** the loss is the pairwise hinge on score differences, (sᵢ + b) − (sⱼ + b) = sᵢ − sⱼ, so the output bias
  cancels and always gets exactly zero gradient.
- **Decision:** keep `f_out = Linear(H, 1)` with bias, so the A0 architecture stays identical to the historical model,
  and record the bias as inactive.

| Variant (and its `_seed1/_seed2` repeats) | Structurally inactive (exactly zero gradient), **in addition to** `f_out.bias` | Total inactive elements (2 blocks) | Not built (absent from total) |
|---|---|---:|---|
| a0_* | – | 1 | – |
| a1_no_cross | `blocks.*.T`; `blocks.*.merge.weight[:, H:2H]` | 1 + 2 × (1 + 65,536) = 131,075 | – |
| a2_no_se | – | 1 | `blocks.*.se` (≈16.7k per block) |
| a4_numeric | `cat.weight` | 1 + 28 = 29 | – (`num_proj`, 8 elements, is added) |
| a5_no_instnorm | – | 1 | `blocks.*.norm` (512 per block) |
| a6_no_padfix | – | 1 | – |

- **The check uses exact slices, as listed.** E.g. A1 requires
  `merge.weight.grad[:, H:].abs().max() <= INACTIVE_ATOL` **and**
  `merge.weight.grad[:, :H].abs().sum() > ACTIVE_MIN`.
- **The element counts are computed by code** from the actual shapes, not typed in. The numbers above are for
  verification.
- **Embedding rows** for codes that never occur in a batch may legitimately be zero. Embeddings are checked per tensor,
  not per row.

---

## 7. Code ownership: skeleton first, then marked regions

All three people edit `tpu_nlp.py`. To avoid merge conflicts, **Person 1 first publishes a skeleton (v0)** that already
contains every shared piece. Persons 2 and 3 edit **only** inside their marked regions.

### 7.1 Skeleton v0 (Person 1, before anyone else edits)
Must contain:
1. **Seed split:**
   - `DATA_SEED` is used by `make_folds` and the `MAX_CONFIGS` sample.
   - `TRAIN_SEED` is used by `set_seed`, model init and the per-epoch RNGs.
   - Remove every other use of `SEED`.
   - Any per-graph RNG must be keyed by `(DATA_SEED, stable_id(graph_name))`, where `stable_id` is the first 8 bytes of
     `hashlib.sha256(name.encode())` as an integer. **Never use Python's `hash()`**: it changes between processes.

1b. **Evaluation-row rule (exact).** This keeps the current rule. It follows the **runtime-stratified principle**
   used by TpuGraphs (configs taken evenly from the runtime-sorted list), but it is **not identical** to the paper:
   - our pool is first capped at 10,000 configs per graph (random sample with `DATA_SEED`), while the paper selects from
     all configurations;
   - our final evaluation uses 3,000 rows, while the paper uses 1,000.

   The paired ablation stays fair because every variant uses the same saved manifest. The rule is deterministic and
   uses no RNG.
   - **Pool:** the configs kept in RAM for graph g, after dedup and the `MAX_CONFIGS` sample with `DATA_SEED`. That's
     `g.runtime`, `g.config_index` (original row ids).
   - **Rows for k configs:** if `len(pool) <= k`, take all rows. Otherwise:
     ```python
     o    = np.argsort(g.runtime, kind="stable")
     pos  = np.unique(np.linspace(0, len(g.runtime) - 1, k).round().astype(int))
     rows = np.sort(o[pos])            # positions in the kept pool
     ```
     It is used with `k = VAL_CONFIGS = 1000` (checkpoint selection) and `k = FINAL_VAL_CONFIGS = 3000` (final
     evaluation).
   - **The rule uses the true runtimes.** That's fine: it's the same fixed set for every variant, and it guarantees
     that fast, medium and slow configs are all present. It must not be changed between variants.

1c. **Evaluation manifest.**
   - **`--stage manifest`** loads all 218 graphs once and writes `evaluation_manifest.npz`. For every graph it stores:
     the name, the **family label**, the fold, the kept-pool original ids (`config_index`), the VAL rows and the FINAL
     rows. Rows are stored
     both as pool positions and as original config ids.
   - **It ships inside the frozen package.**
   - **The train and rescore stages** recompute their rows and **assert they equal the manifest** for every held-out
     graph. On a mismatch they stop: it means different data, `DATA_SEED`, dedup or cap.
   - **`eval_hash`** = sha256 of the manifest file.
   - **`fold_manifest.csv`:** written by the same stage (no data loading needed), with columns
     `graph, family, fold` (218 rows) sorted by graph, using the exact `family()` and `make_folds()` of the frozen
     source. It ships in the package, and the analysis takes family labels **only** from it, never by re-parsing file
     names.

1d. **Fixed scoring permutations.** With cross-attention, a config's score depends on which configs share its chunk, so
   the shuffles used for scoring must be identical across variants and seeds.
   - **Permutation p of graph g:**
     `np.random.default_rng((DATA_SEED, stable_id(g.name), p)).permutation(len(rows))`, with p = 0 for in-training
     validation and p = 0..FINAL_TTA−1 for the final evaluation and rescoring.
   - **It never depends on `TRAIN_SEED`,** the variant or the fold. (The old code used `default_rng(0 + p)`: also fixed,
     but identical for every graph and undocumented.)
   - **Record the policy** in `experiment.json` as `"tta_policy": "rng(DATA_SEED, sha256_id(graph), p)"`.
   - **Optional:** store the permutations of the FINAL rows in the manifest too, so a rescore can assert them.
2. **Variant presets**, applied right after `--set` parsing:
   ```python
   VARIANT = "a0_full"
   ABLATIONS = {                                   # the single intended change of each A-variant
       "a1_no_cross":    {"CROSS_ATTN": False},
       "a2_no_se":       {"SELF_ATTN": False},
       "a4_numeric":     {"CAT_ENCODING": "numeric"},
       "a5_no_instnorm": {"INST_NORM": False},
       "a6_no_padfix":   {"LAYOUT_PAD_FIX": False},
   }
   REPEAT_SEEDS = (1, 2)
   VARIANTS = {"a0_full": {}}
   VARIANTS.update({f"a0_seed{s}": {"TRAIN_SEED": s} for s in REPEAT_SEEDS})
   for name, change in ABLATIONS.items():
       VARIANTS[name] = dict(change)                                        # mandatory (seed 42)
       for s in REPEAT_SEEDS:
           VARIANTS[f"{name}_seed{s}"] = {**change, "TRAIN_SEED": s}        # optional repeats, exist from day 1
   BASE_OF = lambda v: re.sub(r"_seed\d+$", "", v)                          # "a1_no_cross_seed1" -> "a1_no_cross"
   MANDATORY = ["a0_full", "a0_seed1", "a0_seed2"] + list(ABLATIONS)        # the 8 required runs

   # section 6.7: (parameter-name pattern, column slice or None for the whole tensor)
   INACTIVE_BASE = [("f_out.bias", None)]                                   # cancels in the pairwise loss
   INACTIVE_EXTRA = {
       "a1_no_cross": [("blocks.*.T", None), ("blocks.*.merge.weight", ("cols", HIDDEN, 2 * HIDDEN))],
       "a4_numeric":  [("cat.weight", None)],
   }
   inactive_for = lambda v: INACTIVE_BASE + INACTIVE_EXTRA.get(BASE_OF(v), [])
   INACTIVE_ATOL = 1e-7
   ACTIVE_MIN = 1e-10
   ```
   This gives 18 preset names: 3 A0 + 5 ablations + 10 optional seed repeats. All exist in the frozen source, so a
   repeat never needs a new `source_hash`.
3. **Validator:** after parsing, effective settings = defaults + `VARIANTS[VARIANT]`.
   - **The allowed difference from A0** is exactly the keys of the preset: the ablated component, plus `TRAIN_SEED` for
     `_seed1/_seed2` presets.
   - **Refuse to run** if any other setting was overridden. The only exceptions are `--hours`, which is an argument,
     not a setting, and the rescore-only keys in item 8.
   - **Refuse an unknown `VARIANT`.**
4. **Output folder after parsing:**
   - `OUT = BASE / f"out_{VARIANT}"`, created with `mkdir(parents=True, exist_ok=True)`.
   - **Reuse protection (train and prepare stages):** if `OUT/experiment.json` already exists, refuse to start (or
     resume) unless **every** identity field equals the current run:
     - `variant`, `collection`;
     - `source_hash`, `data_manifest_hash`, `fold_hash`, `eval_hash`;
     - `data_seed`, `train_seed`;
     - `all_effective_settings`.

     On a mismatch, print the differing fields and exit. The operator must use a fresh folder; nothing is overwritten
     automatically.
5. **Hashes** (sha256, printed by every stage and stored in `experiment.json`):

   | Hash | What it covers |
   |---|---|
   | `source_hash` | the bytes of `tpu_nlp.py` |
   | `data_manifest_hash` | the sorted list of `split/filename:size` for train/valid/test. It catches missing or partial uploads but **not** content changes. |
   | `fold_hash` | the bytes of `fold_manifest.csv` (graph, family, fold) |
   | `eval_hash` | the bytes of `evaluation_manifest.npz` (item 1c) |

   **Optional:** `data_content_hash` (sha256 of every npz) can be computed once by `--stage manifest` and checked by each
   person once after upload. It's slow on 218 large files, so it isn't part of every check.
6. **Recording settings: one immutable identity file, plus per-job records.**
   - **`--stage prepare`** (run by `run_variant.sh` **before** it submits any fold job, on the login node, no GPU):
     - computes the identity and writes `OUT/experiment.json` **atomically** (write `.tmp`, then `os.replace`);
     - if the file already exists, it only validates it (all identity fields must match; otherwise it refuses).
   - **`experiment.json` holds only deterministic, variant-level identity**, so it is the same whoever writes it:
     - `variant`, `reference` ("a0_full"), `collection`;
     - `data_seed`, `train_seed`, `tta_policy`;
     - all four hashes;
     - `changed_settings`, `all_effective_settings`;
     - `param_count_total`, `inactive_params`, `param_count_effective`.

     After creation it is **never modified by any stage**.
   - **Fold jobs** (train) read and validate `experiment.json` and refuse on any mismatch. They **never write it**.
   - **Each fold job writes its own record** `OUT/runs/fold<K>_<jobid>.json` with: fold, SLURM job id, host, user, full
     command line, start and end time, exit code, resumed-from epoch, and effective configs per step. Resubmitted jobs
     add a new file and never overwrite an old one.
7. **Last-epoch evaluation:** at the end of each fold, evaluate the last-epoch model with the same final protocol (3,000
   rows, 10 TTA) **in addition to** the best checkpoint. Store `per_graph` (best) and `per_graph_last` in
   `done_foldK.json`.
8. **`--stage rescore`:** loads `out_<VARIANT>/model_foldK.pt` and re-evaluates the held-out graphs with other
   `FINAL_TTA` / `EVAL_CHUNK` values.
   - **Its own identity rule:** compare against `experiment.json` excluding exactly `{EVAL_CHUNK, FINAL_TTA}`. Every
     other field and setting must still match. The validator allows these two overrides **only** when
     `--stage rescore`.
   - **`experiment.json` is not modified.**
   - **Output file names encode the settings:** `OUT/rescore/chunk<C>_tta<T>.json` (e.g. `chunk32_tta10.json`,
     `chunk64_tta1.json`, `chunk128_tta10.json`). Each contains the settings, the per-graph τ of all 5 folds, and the
     source of the checkpoints. An existing file with the same name is never overwritten; it is refused.
   - **Rows come from the manifest. Permutations follow item 1d** (with `FINAL_TTA=1`, only permutation 0 is used).
9. **Check stage additions:** `--stage check` prints:
   - `VARIANT`, `OUT`, the effective-setting diff vs A0, `param_count_total` / `param_count_effective`;
   - `source_hash`, `data_manifest_hash`, `fold_hash`, `eval_hash` (of the shipped manifest);
   - forward finiteness, the config-order assertion, and the structural gradient check using `inactive_for(VARIANT)`
     with `INACTIVE_ATOL` / `ACTIVE_MIN` (section 6.7);
   - the thresholds and observed inactive-gradient maximum / active-gradient minimum.

   It ends with `CHECK OK`.
10. **New setting with a default that does not change A0:** `CAT_ENCODING="embedding"`. The skeleton
    reads it; Person 3 implements its numeric path.
11a. **`Block.__init__`:** `self.merge = nn.Linear(2 * H, H)`, **unconditionally**. It no longer depends on
    `CROSS_ATTN`, so A0 and A1 build the same layers. A0 behaviour is unchanged, because A0 already uses 2H.
11. **Marked regions,** the only places Persons 2 and 3 may edit:
    ```python
    # >>> P2 REGION A1: Block.forward (cross zero-fill) >>>
    ...
    # <<< P2 REGION <<<

    # >>> P3 REGION A4: TGraphModel.__init__ / forward (numeric encoding, num_proj) >>>
    ...
    # <<< P3 REGION <<<
    ```
12. **Job scripts:**
    - **`run_variant.sh <VARIANT>`:**
      1. runs `python tpu_nlp.py --stage prepare --set VARIANT=<VARIANT>` and **stops if it fails**;
      2. only then submits one fold lane by default (0→1→2→3→4), with `EXTRA="--set VARIANT=<VARIANT>"` and job name
         `ab_<VARIANT>_f<FOLD>`, so logs are `logs/ab_<VARIANT>_f<FOLD>_<jobid>.out`.

      Note: `prepare` needs the evaluation manifest and parameter counts. It reads the manifest shipped in the package,
      and builds the model on CPU to count parameters, so no data loading or GPU is needed.
    - **`train_fold.sh`:** keeps passing `EXTRA` through resubmits, and keeps the job name.
    - **`check_variant.sh <VARIANT>`:** runs the interactive quick check via `srun`.
    - **`status.sh <VARIANT>`:** shows the queue plus finished folds for that variant.
13. **`package_results.sh <VARIANT>`** (section 10).
14. **The package also contains** `setup_env.sh`, `evaluation_manifest.npz`, `ablation_table.py` (section 12) and this
    document.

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
1. Merge the two owned regions and apply the central A3-removal migration described in the scope amendment to get **frozen v2**. Preserve the published skeleton v0.2 for the A0 equivalence comparison.
2. Run the following freeze checks:
   - **Full GPU checks:** all 8 names in `MANDATORY`, plus two representative combined repeat presets:
     `a1_no_cross_seed1` and `a4_numeric_seed1`. Each must end with `CHECK OK`.
   - **CPU preset/identity validation:** all 18 preset names. This builds each model, verifies the preset's exact
     setting diff, structural parameter accounting, output path, and immutable identity without running the expensive
     learning check.
   - The generated repeat mechanism is shared by the retained ablations, so the two combined GPU smoke checks cover both ownership
     regions while the CPU pass validates every optional name.

   Every checked preset must have:
   - identical `fold_hash`, `data_manifest_hash` and `eval_hash` across variants;
   - an effective-setting diff of exactly the preset keys.
3. **Check that A0 is unchanged** by comparing frozen v2 with skeleton v0 on the same GPU. Load the same initial
   weights (same `TRAIN_SEED`), score the same 64 configs of 3 small graphs in eval mode, then require:
   - the same `state_dict` keys and shapes, and the same `param_count_total`;
   - `torch.allclose(scores_v1, scores_v0, rtol=1e-5, atol=1e-6)`;
   - one training step from the same state gives `allclose` parameters with `rtol=1e-4, atol=1e-6`.

   Bit-for-bit equality is **not** required: GPU sparse operations aren't deterministic.
4. Publish:
   - `frozen_v2.zip` (including `evaluation_manifest.npz`);
   - `source_hash`, `data_manifest_hash`, `fold_hash`, `eval_hash`;
   - the approved command list and the check logs.
5. **After the freeze, nobody edits the source.** If a real bug is found:
   - stop all variants;
   - Person 1 fixes it centrally and publishes the next frozen version;
   - **every** affected output is invalidated and rerun, including A0.

---

## 8. Cluster accounts and setup (everyone)

**Each person runs on their own TC1 account.**

**How many GPU jobs actually run at once is not confirmed.** Past evidence suggests **one**:
- The two-lane fold scripts were meant to run 2 folds in parallel.
- The xla:random folds on 23 Oct started at 12:46, 13:55, 15:05, 16:17 and 17:28. Each started only when the previous one
  ended (~1.1 h per fold), so they ran strictly one after another.
- xla:default ran the same way.

**Person 1 confirms on day 1:**
```bash
sacctmgr show qos normal format=name,maxjobspu,maxsubmitpu,maxtrespu%30
command squeue -u "$USER" -o "%.10i %.20j %.2t %.10M %R"     # during a run: how many are R vs PD
```

**Plan for 1 running GPU per account.** If 2 run, everything simply finishes sooner.

**One variant at a time per person:** `run_variant.sh` defaults to one sequential fold lane, leaving room for its successor within the two-submitted-job limit. Two lanes are allowed only after Person 1 confirms the account can accommodate successor submissions. Start the next variant only after `status.sh` shows 5/5 folds for the current one.

**Setup checklist** (each person, while the code work is in progress):
1. Upload `frozen_v2.zip` (when published) and unzip it to `~/tpu_ablation/`. Run `sed -i 's/\r$//' *.sh`.
2. Upload the data: `~/tpu_ablation/data/npz/layout/nlp/default/{train,valid,test}/*.npz` and
   `~/tpu_ablation/data/sample_submission.csv`.
3. Environment: run `bash setup_env.sh` (ends with `ENV OK`); it verifies an existing activation script or builds the locked environment. If versions differ, preserve the old environment and follow the setup diagnostic.
4. Run `bash check_variant.sh a0_full </dev/null`. The printed `source_hash`, `data_manifest_hash`, `fold_hash` and `eval_hash`
   must equal Person 1's published values. **If any hash differs, stop and tell Person 1** (wrong file, partial upload
   or edited source).
5. Run `bash check_variant.sh <each of your variants> </dev/null`: `CHECK OK`, with the diff showing only the preset key.

**Submit:**
```bash
cd ~/tpu_ablation && bash run_variant.sh a1_no_cross
bash status.sh a1_no_cross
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

### Person 2: architecture (A1 → A2)
Implements the P2 region (A1 zero-fill), verifies A2, and runs `a1_no_cross`, `a2_no_se` from frozen
v1 (≈ 7.5 GPU-h).

Person 2 must not:
- touch data preparation, encoding, folds, seeds, epochs or evaluation;
- add "helpful" extra changes;
- run from an unfrozen copy;
- drop a result that contradicts expectations.

### Person 3: features (A4 → A5 → A6)
Implements the P3 region (A4 `CAT_ENCODING`) and runs `a4_numeric`, `a5_no_instnorm`, `a6_no_padfix` from frozen v2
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
Day 2   P1: merge -> frozen v2, 8 mandatory GPU checks + 2 optional-repeat GPU smoke checks,
        CPU identity validation for all 18 presets, publish hashes + commands
Day 2-4 P1: a0_full -> a0_seed1 -> a0_seed2
        P2: a1_no_cross -> a2_no_se
        P3: a4_numeric -> a5_no_instnorm -> a6_no_padfix
        (one variant = 5 folds × ~0.75 h = 3.75 GPU-h; see the estimate below)
Day 4-5 P1: C-series rescoring, collection, analysis, tables
```

**Total training:** 8 runs × 5 folds × ~0.75 h ≈ **30 GPU-hours** (P1/P3 ≈ 11.25 GPU-h each; P2 ≈ 7.5 GPU-h). Wall time depends on
GPU concurrency, which must be confirmed first:

| Situation | Wall time for the training phase |
|---|---|
| 3 accounts, **2 running GPUs each** (best case, unconfirmed) | ≈ 6–8 h |
| 3 accounts, **1 running GPU each** (planning case; matches past runs) | ≈ 12–15 h |
| GPUs limited project-wide or by a shared queue | 30+ h, plus queueing |

Add queue waiting time in every case. Partition load varies.

### Phase-by-phase input/output contract

This section is the operational handoff contract. It consolidates the requirements that are specified in detail in
sections 7–12; it does not replace those details. **Do not start a phase until every required input for that phase has
been received and verified.** The three people may use separate accounts and separate folder paths. Files are exchanged
at phase boundaries; a shared live filesystem is not required.

| Phase | Person | Required input | Work | Required output / handoff | Complete when |
|---|---|---|---|---|---|
| 0. Kickoff | P1 | This document; the verified Git-LFS historical archive and extracted `layout_nlp_default/tpu_nlp.py`; access to the canonical data and a TC1 account | Verify the archive checksum and historical source hash; compare it with any reconstruction; confirm the authoritative A0 starting implementation; then build the common protocol infrastructure in section 7.1 | A short source-comparison report; a versioned `skeleton_v0.zip`; its SHA-256 and `source_hash`; setup instructions; generated manifests; initial check logs | The historical source is accounted for, every unexplained difference is resolved, and P1 has published one identifiable skeleton archive and its hashes |
| 0. Kickoff | P2, P3 | This document, role assignment, TC1 accounts and canonical data location | Read the whole document; prepare account/data/environment without editing the source | Setup status: account, data location and `ENV OK` (or an exact blocker) | Environment is ready and skeleton v0 has been received |
| 1. Owned implementation | P2 | The exact `skeleton_v0.zip` and published hash | Edit only the P2 marked region; implement A1; verify A2 behaviour; check A0, A1 and A2 | P2-region patch/diff; complete check output for `a0_full`, `a1_no_cross`, `a2_no_se`; total/effective parameter counts; warnings | All three checks pass and the diff contains no changes outside the P2 region |
| 1. Owned implementation | P3 | The exact `skeleton_v0.zip` and published hash | Edit only the P3 marked region; implement A4; verify A5/A6; check A0 and A4–A6 | P3-region patch/diff; complete check output for `a0_full`, `a4_numeric`, `a5_no_instnorm`, `a6_no_padfix`; total/effective parameter counts; warnings | All four checks pass and the diff contains no changes outside the P3 region |
| 1. Owned implementation | P1 | Published skeleton v0 | Remain protocol owner; answer contract questions; do not make unannounced changes to the skeleton while P2/P3 work | Any clarifications sent to both teammates; if the skeleton changes, a new versioned archive and hash | P2 and P3 have returned their owned diffs and checks |
| 2. Merge and freeze | P1 | The two owned diffs, their check outputs and skeleton v0 | Review and merge the owned region patches; apply the central A3-removal migration; perform all freeze checks in section 7.3 | `frozen_v2.zip`; archive SHA-256; `source_hash`, `data_manifest_hash`, `fold_hash`, `eval_hash`; approved command list; full GPU and CPU identity check logs | Every required freeze check passes and the immutable package is published |
| 2. Merge and freeze | P2, P3 | No new source; wait for P1's frozen package | Do not train from skeleton v0 or a locally patched copy | Acknowledgement that local development copies will not be used for official runs | Each has received `frozen_v2.zip` and its published identities |
| 3. Preflight | P1, P2, P3 | The same `frozen_v2.zip`, canonical data, published identities and role-specific commands | Extract independently; run `setup_env.sh` if needed; run `check_variant.sh a0_full` and checks for every assigned variant; compare all identities | One preflight message per person containing account, package SHA-256, all four identity hashes, assigned variants and `CHECK OK` outputs | Every hash matches P1's publication and every assigned check ends with `CHECK OK`; otherwise stop |
| 4. Mandatory training | P1 | Passed preflight | Run `a0_full`, then `a0_seed1`, then `a0_seed2` | Three local completed result folders, including checkpoints, histories, logs and `done_fold*.json` | Each variant has 5/5 folds complete |
| 4. Mandatory training | P2 | Passed preflight | Run `a1_no_cross`, then `a2_no_se` | Two local completed result folders, including checkpoints, histories, logs and `done_fold*.json` | Each variant has 5/5 folds complete |
| 4. Mandatory training | P3 | Passed preflight | Run `a4_numeric`, then `a5_no_instnorm`, then `a6_no_padfix` | Three local completed result folders, including checkpoints, histories, logs and `done_fold*.json` | Each variant has 5/5 folds complete |
| 5. Result return | P1 | Three completed P1 result folders | Run `package_results.sh` for each variant and retain resume states on TC1 | `result_a0_full.zip`, `result_a0_seed1.zip`, `result_a0_seed2.zip`; each archive's SHA-256; three section-10 status messages | P1 verifies each archive manifest and the analysis owner can read all three archives |
| 5. Result return | P2 | Two completed P2 result folders | Package each variant and retain resume states on TC1 | `result_a1_no_cross.zip`, `result_a2_no_se.zip`; each archive's SHA-256; two status messages | P1 verifies each archive manifest and all hashes/identities match |
| 5. Result return | P3 | Three completed P3 result folders | Package each variant and retain resume states on TC1 | `result_a4_numeric.zip`, `result_a5_no_instnorm.zip`, `result_a6_no_padfix.zip`; each archive's SHA-256; three status messages | P1 verifies each archive manifest and all hashes/identities match |
| 6. Rescore and analysis | P1 | All eight valid result archives; A0 best checkpoints; manifests; frozen analysis code | Run C1/C2 rescoring; perform the section-12 identity checks and statistical analysis; do not select or discard results by score | C-series rescore JSON/logs; completed retained A-series table; seed-variation report; family-bootstrap CIs; family-level Wilcoxon results; per-graph/last-epoch outputs; report-ready interpretation | Every mandatory row is populated from observed results and every archive passes the pre-check |
| 6. Rescore and analysis | P2, P3 | Questions or audit requests from P1, if any | Clarify job warnings or resend a corrupt/incomplete archive; do not rerun or filter a result without agreement | Corrected transfer or written explanation, only if requested | P1 confirms the handoff is readable and complete |

**Preflight message template (one per person):**
```text
Person / account:     P<1|2|3> / <username>
Package SHA-256:      ...
source_hash:          ...
data_manifest_hash:   ...
fold_hash:            ...
eval_hash:            ...
Assigned variants:    ...
Environment check:    ENV OK
Variant checks:       CHECK OK (<list>)
Problems/warnings:    none | <exact details>
```

**Transfer rule:** send versioned archives, not loose source files. A different username or absolute path is allowed;
different archive contents, data, folds, evaluation rows or source identities are not. Section 10 defines the exact
contents and status message for every result archive.

**Optional repeat phase (not part of mandatory completion):** if section 12 classifies a retained ablation result as
inconclusive under one seed, P1 may authorize that variant's owner to run the already-frozen `<variant>_seed1` and
`<variant>_seed2` presets. The input is the unchanged frozen v2 package plus P1's written authorization; the output is
two additional section-10-compliant result archives and status messages. No code or protocol change is allowed.

---

## 10. Returning results

When a variant shows 5/5 folds done:
```bash
cd ~/tpu_ablation && bash package_results.sh <VARIANT>      # -> ~/result_<VARIANT>.zip
```

`package_results.sh` (written by Person 1 in the skeleton):

| Includes | Excludes |
|---|---|
| `experiment.json` | `state_fold*.pt` (resume state, including optimizer, ~10 MB each) |
| `done_fold*.json` (per-graph τ, best and last epoch) | any other `*.pt` |
| `history_fold*.csv` | |
| `runs/*.json` (per-job records) | |
| `rescore/*.json` (if any) | |
| `model_fold*.pt` (best checkpoints, ~3 MB each, ≈ 16 MB per variant) | |
| `logs/ab_<VARIANT>_*` | |
| a copy of `tpu_nlp.py`, `evaluation_manifest.npz` and `fold_manifest.csv` | |

The script also writes `MANIFEST.txt` with the file list, sizes and sha256, and it checks that 5 `done_fold*.json`
exist. The best checkpoints are included because they are small and allow rescoring or auditing without the original
account. Resume states stay on the cluster until the study is finished.

- **Upload:** `result_<VARIANT>.zip` goes to the shared team folder `ablation_results/` (agree on one Google Drive or
  OneDrive folder).
- **Post a status message:**
  ```text
  Variant:            a1_no_cross
  Account:            <username>
  source_hash:        <first 12 chars>
  data_manifest_hash / fold_hash / eval_hash: <first 12 chars each>
  Job IDs:            ...
  Folds done:         5/5
  Problems/warnings:  (OOM warnings in .err are normal; anything else here)
  ```
- **Nothing is deleted, filtered or rerun** without telling Person 1.

---

## 11. SLURM notes
- For development and preflight checks, use `bash check_variant.sh <VARIANT> </dev/null`. This disables `srun --pty`, avoiding the terminal cleanup error seen on P2's account. Preserve failed diagnostic logs; do not weaken the wrapper's success criteria.
- Partition `UGGPU-TC1`, QoS `normal`, V100 32 GB, 6 h wall limit. Training exits with code 3 near the limit, and
  `train_fold.sh` resubmits the same fold, which resumes from `state_foldK.pt`.
- `EXTRA` is passed through `sbatch --export=...,EXTRA="$EXTRA"`. That list is comma-separated, so **never put a comma
  inside `EXTRA`**. With presets, `EXTRA` is only `--set VARIANT=<name>`.
- `CUDACachingAllocator ... OOM` warnings in `.err` files are expected: the code retries with fewer configs. A Python
  traceback is not expected.

---

## 12. Statistical analysis (`ablation_table.py`, Person 1)

**Pre-check:** refuse to compare two variants unless their `source_hash`, `data_manifest_hash`, `fold_hash` and
`eval_hash` match, and unless their settings differ only by the preset keys.

For every held-out graph g and variant v: `Δ_g = τ_v,g − τ_A0,g` (`a0_full`).

**Report per variant:**
- mean τ;
- mean and median paired Δ;
- 95% CI of the mean Δ from a **family-cluster bootstrap** (resample model families, keep all their graphs; 10,000
  resamples). This is the primary interval.
- a graph-level bootstrap CI (secondary);
- a Wilcoxon signed-rank p-value on **family-averaged** Δ (one value per model family). Graphs within a family aren't
  independent, so a graph-level test would overstate the evidence. It is secondary and labelled as such.
- better / worse / tied counts (tie = |Δ| < 1e-4);
- the same Δ and CI computed on `per_graph_last` (last-epoch robustness);
- best epoch per fold, `param_count_total` and `param_count_effective`, runtime, effective configs per step.

**Seed variation (A0 with training seeds 42, 1, 2), reported descriptively:**
- the mean τ of each seed, and the mean and range across the 3;
- **all three pairwise** paired differences (42 vs 1, 42 vs 2, 1 vs 2), each with its family-bootstrap CI. No seed is
  privileged;
- per graph, the standard deviation and range of τ across the 3 seeds. Report the median and 90th percentile, and list
  the graphs with the largest spread;
- **observed seed variation** = the largest |mean Δ| among the three pairs.

**Interpretation rules,** written down before any A-result is seen:
- **Primary evidence:** the family-bootstrap CI of the variant's paired Δ vs `a0_full`.
- **Clear effect:** the CI excludes 0 **and** |Δ| is clearly larger than the observed seed variation.
- **Inconclusive under one variant seed:** |Δ| is within the observed seed variation, even if the CI excludes 0. Before
  making any claim about such a variant, run its existing presets `<variant>_seed1` and `<variant>_seed2` (no code
  change). Then report:
  - the same-seed paired differences: `<v>_seedS` vs `a0_seedS` for S = 42, 1, 2;
  - the 3-seed comparison: per graph, (mean τ of the 3 variant seeds) − (mean τ of the 3 A0 seeds), with a
    family-bootstrap CI.
- **No detectable effect:** the CI includes 0 and |Δ| is within the seed variation. Write "no detectable effect at this
  sample size", not "no effect".

Three A0 seeds measure the noise; they don't make a universal significance threshold. These rules describe evidence and
are never criteria for choosing a new model.

**Optional extra GPU budget:** the 2 extra seeds of one inconclusive variant cost 7.5 GPU-h. Budget for 1–2 variants.
These repeats are **not** part of the definition of done; the 8 runs in `MANDATORY` are.

**Final table template** (never fill a cell with expected or paper numbers):

| ID | Variant | Mean τ | Paired Δ vs A0 | 95% family CI | Better / worse / tied | Last-epoch Δ | Params (total / effective) | Reading |
|---|---|---:|---:|---|---|---:|---|---|
| A0 | Full (seed 42) | | – | – | – | – | | reference |
| A0′ | Full (seed 1) | | | | | | | seed variation |
| A0″ | Full (seed 2) | | | | | | | seed variation |
| A1 | No cross-config attention | | | | | | | |
| A2 | No SE attention | | | | | | | |
| A4 | Numeric encoding (configs + layout) | | | | | | | |
| A5 | No instance norm | | | | | | | |
| A6 | No padding fix | | | | | | | |

---

## 13. After the retained A-series
- **C-series (inference sensitivity, A0 checkpoints only, no retraining):**
  - C1: `FINAL_TTA` 1 vs 10;
  - C2: `EVAL_CHUNK` 32 / 64 / 128;
  - C3: single fold vs 4-fold ensemble vs full-data model. CV can't measure C3; it needs Kaggle submissions that
    differ only in this collection's rows, or a nested design. Only run it with one of those.
- **B-series (design sensitivity, only after the retained A-series are reviewed; predeclare the hypothesis and values):**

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
1. All A-series and seed runs used **one** `source_hash`, `data_manifest_hash`, `fold_hash` and `eval_hash`.
2. All 5 folds finished for the 8 mandatory variants (`MANDATORY`). Optional seed repeats, if run, are reported
   too.
3. Every output folder has a complete `experiment.json`.
4. Every held-out graph has best-epoch and last-epoch τ for every variant.
5. Family- and graph-bootstrap summaries exist, plus the descriptive 3-seed A0 variation (all pairs and per-graph
   spread).
6. No result is excluded for being weak or unexpected.
7. The report distinguishes our grouped CV from TGraph's protocol, and notes that A1's implementation (zero-fill)
   differs from the earlier xla:default run.
8. C-series results are labelled inference sensitivity.
9. Unrun experiments are marked "planned", never reported as findings.

---

## 15. Copy-paste prompts for each teammate's AI

### Common instruction (prepend to every prompt)
```text
Read TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md completely before acting; it is the current plan.
Do not run training experiments or invent results; the human runs jobs on the TC1 SLURM cluster.
Edit only what your role owns (Person 2/3: only your marked region). Preserve all A0 defaults.
If the document and the actual source disagree, stop and report the conflict before editing.
Give code, the exact commands to run, and what the expected check output should look like.
```

### Person 1
```text
You are the protocol owner. If continuing from published skeleton v0.2 and the completed P2 handoff, follow the scope amendment: preserve those artifacts, integrate P2/P3, remove A3 centrally from source/presets/checks/analysis, and publish the verified frozen package. The requirements below describe the implementation contract, not a request to rebuild completed work.
Before editing, retrieve and verify the Git-LFS historical archive exactly as described in
section 5. Compare its layout_nlp_default/tpu_nlp.py (SHA-256
1707c7c4b3926f1689de4d6145ca8b9ca8dbc07ba8aac250aaf22ee054f6b1fe) with any reconstructed source. Report every
difference and resolve anything outside the planned protocol changes. Then build skeleton v0 exactly as in section 7.1
from the verified authoritative layout:nlp:default implementation:
- split SEED into DATA_SEED / TRAIN_SEED (stable sha256-based per-graph ids, never Python hash());
- the exact evaluation-row rule (1b) and --stage manifest writing evaluation_manifest.npz, with train/rescore
  asserting their rows equal the manifest;
- VARIANT presets generated from ABLATIONS incl. _seed1/_seed2 repeats (18 names) + validator; output folder after
  --set, with reuse refused unless every identity field matches;
- fold_manifest.csv (graph, family, fold) and family labels in the evaluation manifest;
- INACTIVE_BASE = f_out.bias for every variant, plus INACTIVE_EXTRA per ablation;
- fixed scoring permutations rng(DATA_SEED, stable_id(graph), p), independent of TRAIN_SEED (1d);
- the four hashes (source, data_manifest, fold, eval); --stage prepare that writes an immutable experiment.json
  atomically before any fold job (fold jobs only validate it and write runs/fold<K>_<jobid>.json);
- structural parameter accounting with the INACTIVE table incl. tensor slices (6.7), using and printing
  INACTIVE_ATOL=1e-7 / ACTIVE_MIN=1e-10 rather than exact floating-point equality;
- merge = Linear(2H, H) unconditionally in Block.__init__;
- last-epoch final evaluation; --stage rescore with its own identity rule (only EVAL_CHUNK / FINAL_TTA may differ)
  writing rescore/chunk<C>_tta<T>.json, never touching experiment.json;
- the extended check stage with the zero-gradient table;
- placeholder CAT_ENCODING flag and marked P2/P3 regions;
- run_variant.sh / check_variant.sh / status.sh with per-variant job names, and package_results.sh (section 10), with
  every result archive including both evaluation_manifest.npz and fold_manifest.csv;
  use full GPU checks for the 8 mandatory presets plus a1_no_cross_seed1 / a4_numeric_seed1, and CPU identity checks
  for all 18 preset names;
Set EVAL_CHUNK=64 and CONFIGS_PER_GRAPH=64 as defaults. Do not change the architecture's A0 behaviour.
Show a diff against the original file, the check commands, and the allclose comparison script for the freeze (7.3).
Later: write ablation_table.py as in section 12 (family bootstrap primary, family-level Wilcoxon, descriptive
3-seed A0 variation).
```

### Person 2
```text
You own A1 and A2. Starting from the published skeleton, edit ONLY the "P2 REGION" in Block.forward:
CROSS_ATTN=False -> cross = zeros_like(eta), keep the concat (merge is already Linear(2H,H) in the skeleton's
__init__; do not edit __init__). Keep message passing enabled in every retained variant.
Verify SELF_ATTN=False only removes SE. Provide the region diff and check commands for a0_full, a1_no_cross,
a2_no_se. After the freeze, give the run order a1 -> a2 using run_variant.sh.
```

### Person 3
```text
You own A4, A5, A6. Starting from skeleton v0, edit ONLY the "P3 REGION" in TGraphModel: add CAT_ENCODING.
"embedding" must reproduce the current model exactly. "numeric": values -1..5 after padding policy, scaled by 1/5,
one shared nn.Linear(1, CAT_EMB) with bias, named num_proj and built ONLY when CAT_ENCODING=="numeric", for both
layout slots and config slots; non-configurable nodes keep the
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
