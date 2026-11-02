# Problem Statement — Google: Fast or Slow? Predict AI Model Runtime

## 1. Objective

Build a machine-learning system that ranks compiler configurations for an AI computation graph by their predicted execution runtime on TPU hardware. The goal is to identify fast configurations **without executing every candidate**.

This project is based on the Kaggle competition **Google — Fast or Slow? Predict AI Model Runtime** and its **TpuGraphs** dataset. An AI computation is represented as an XLA HLO graph: nodes represent tensor operations and edges represent tensor dependencies. Compiler configuration choices can substantially affect runtime.

**Official competition:** https://www.kaggle.com/competitions/predict-ai-model-runtime/overview  
**Official dataset details:** https://www.kaggle.com/competitions/predict-ai-model-runtime/data  
**Reference code/dataset:** https://github.com/google-research-datasets/tpu_graphs

## 2. Scope and Tasks

The competition has five data collections:

- `tile:xla`
- `layout:xla:random`
- `layout:xla:default`
- `layout:nlp:random`
- `layout:nlp:default`

The **tile** task selects graph-level tile-size configurations. The **layout** tasks select node-level tensor-memory layouts. They have different feature representations and evaluation metrics; do not treat them as interchangeable.

**Current team focus (based on previous experiments):** `tile:xla`. If the repository or course requirements indicate a different scope, inspect them and confirm before implementing changes. Do not assume a tile-only model satisfies the full five-collection competition.

## 3. Tile Dataset Format

Each `.npz` file represents one graph with `n` nodes, `m` edges, and `c` candidate configurations. Tile data lives under:

```text
npz/tile/xla/{train,valid,test}/*.npz
```

Important fields:

| Field | Shape | Meaning |
| --- | --- | --- |
| `node_feat` | `(n, 140)` | Per-node numerical features |
| `node_opcode` | `(n,)` | Operation type identifier |
| `edge_index` | `(m, 2)` | Directed graph connectivity; the dataset documents `[u, v]` as `u` consuming `v` |
| `config_feat` | `(c, 24)` | Candidate tile configuration features |
| `config_runtime` | `(c,)` | Measured runtime (nanoseconds), when labels are provided |
| `config_runtime_normalizers` | `(c,)` | Runtime of a reference/default configuration for each measurement, when provided |

A useful training target is normalized runtime:

```text
normalized_runtime = config_runtime / config_runtime_normalizers
```

Do not assume labels are present in test files. Inspect actual file keys and shapes before designing loaders.

## 4. Evaluation

### Tile collection

For each graph, predict an ordering of candidate configuration indices from fastest to slowest. The evaluation uses the **best actual runtime among the first 5 predicted configurations**, compared with the fastest actual configuration across all candidates.

For a graph, define:

```text
slowdown@5 = min(actual_runtime among predicted top 5) / min(actual_runtime among all candidates) - 1
score@5 = 1 - slowdown@5
```

The tile score is averaged over evaluated graphs. **Higher is better**. A perfect top-5 selection gives `score@5 = 1`; scores can be negative for sufficiently poor selections.

For this project, use the competition's official evaluation implementation or replicate it carefully. Validate whether the relevant runtime values should be normalized using `config_runtime_normalizers` according to the dataset instructions. Preserve graph-level averaging rather than accidentally averaging individual candidates.

### Layout collections

Layout tasks are evaluated using Kendall's tau correlation between predicted and actual configuration rankings. Their submission requires a complete permutation of configuration indices, not just five entries.

### Overall competition

The competition combines the five collections into a final score. Do not report a tile-only validation score as the overall competition score.

## 5. Submission Contract

The Kaggle submission is a CSV with:

```csv
ID,TopConfigs
```

- Each test `.npz` file gets one row.
- `ID` is `<collection>:<test_filename_without_extension>`.
- `TopConfigs` contains configuration indices separated by semicolons, ordered from predicted fastest to slowest.
- For `tile:xla`, only the first **5** indices affect scoring.
- For `layout:*`, provide a complete ordering of all configurations.

Verify the exact expected IDs and output format against `sample_submission.csv` before submission.

## 6. Known Team Experiments (Not Official Dataset Facts)

Earlier team experiments on `tile:xla` reported:

| Method | Mean slowdown@5 | Score (`1 - slowdown`) |
| --- | ---: | ---: |
| Candidate index order | 0.023795 | 0.976205 |
| Learned ExtraTreesLite | 0.112081 | 0.887919 |

The learned baseline used a NumPy-based extremely randomized tree ensemble and engineered graph/configuration features. **These numbers are prior experimental reports, not independently verified here.** Reproduce them in the current repository before relying on them.

The strong index-order result is an important diagnostic signal. Investigate whether it reflects meaningful ordering, dataset construction, evaluation artifacts, or a shortcut that may fail to generalize. Do not presume candidate indices are legitimate predictive features or assume index order will remain strong on hidden test graphs.

## 7. Technical Challenges

1. **Learning to rank rather than just predicting runtime:** The metric rewards including at least one near-optimal candidate in the top five.
2. **Graph representation:** Runtime depends on graph operations, topology, and interaction with tile configuration.
3. **Variable graph and candidate sizes:** Different `.npz` files contain different numbers of nodes, edges, and configurations.
4. **Generalization:** Evaluate on held-out graphs; avoid leaking graph-specific labels or using validation/test labels for training.
5. **Candidate-order shortcuts:** Diagnose index-order performance explicitly and evaluate robustness against baselines.
6. **Efficiency:** Keep training and inference feasible with available compute and memory.

## 8. Implementation and Research Expectations for Codex

Before changing code:

1. Inspect the repository structure, README, data-loading code, metric implementation, and existing experiment outputs.
2. Confirm which dataset collections are in scope and what data is actually available locally.
3. Reproduce the current validation score and verify the metric implementation.
4. Establish a simple, deterministic baseline (including candidate-index order if appropriate).
5. Identify the largest performance bottleneck or modeling limitation before proposing a new model.

For each experiment:

- Keep train, validation, and test separation strict; never use test runtime labels.
- Evaluate at **graph level** using the correct competition metric.
- Compare against the same baseline and split.
- Record model settings, seed, dataset scope, runtime, memory use where available, and validation score.
- Prefer reproducible scripts and small, testable changes over speculative large rewrites.
- Preserve existing working baselines unless explicitly instructed otherwise.
- Never claim leaderboard improvement without an actual submission result.

Potential modeling directions include improved graph aggregation, interactions between `node_feat`/`node_opcode` and `config_feat`, pairwise or listwise ranking objectives, and graph neural networks. These are **research options**, not mandatory implementation requirements.

## 9. Success Criteria

A successful solution should:

- Correctly load and validate the relevant TpuGraphs data.
- Produce a valid candidate ranking for each graph.
- Match the official evaluation behavior on local validation data.
- Improve meaningfully on a reproducible baseline, or explain why a stronger baseline is difficult to beat.
- Generate a correctly formatted submission for the chosen scope.
- Provide clear experiment records, limitations, and reproducible instructions.

## 10. Important Distinction

**The objective is to choose fast compiler configurations, not to make the model itself execute faster by optimizing its training code.** Model efficiency matters operationally, but the prediction target is the *runtime of a graph under different compiler configurations*.

---

## 11. NTU SC4000 Machine Learning — School Project Requirements

**Source:** NTU SC4000/CZ4041/CE4041 Machine Learning, *Course Project Description* (course slides). These are **course requirements**, separate from Kaggle's competition rules. Treat them as binding constraints when planning experiments and deliverables.

### 11.1 Course context and grading

- Group project, **3–5 students**; this team has **5 members**.
- The competition must be selected from the course-approved list. **Google — Fast or Slow? Predict AI Model Runtime** is on that list.
- **Project report: 30%** of the course assessment; **presentation video: 5%**.
- Report assessment considers **public-leaderboard performance, convincingness, solution novelty, and writing**. The slides indicate priority: **convincingness = leaderboard performance > solution novelty = writing**.
- Leaderboard performance is judged by **relative ranking** on the competition's **public leaderboard**, using bands **top 10%, top 30%, top 50%, top 70%, and the rest**. Do not confuse local validation score with an official public leaderboard result.

### 11.2 Submission deadline and files

**Deadline: 13 November 2026, 11:59 p.m. (Singapore time), via NTULearn.** The team aims to finish at least one week earlier (internal target: **6 November 2026**).

Submit:

1. **Project report** (`.pdf` or `.doc`).
2. **Presentation video link** in a `.txt` file.
3. **Final Kaggle prediction `.csv` or `.ipynb` with saved models** corresponding to the chosen competition submission.

The school states that **the report and video are assessed**; the Kaggle file is used to verify reported results. Source code may be requested for additional checking.

### 11.3 Project report requirements

- Use the **AAAI paper template**.
- **Maximum 10 pages total, including references**. Violating the format incurs a **50% report penalty**.
- Focus on **what the team actually implemented and tested**, not a generic literature survey.
- Include:
  - **Introduction:** competition and challenges; summary of approach and novelty; **specific roles and contributions of every team member**; Kaggle evaluation score, ranking position, and **relative ranking**, with **screenshots** as evidence.
  - **Methodology:** preprocessing, feature engineering/representation learning, models, and technical rationale.
  - **Experimental results and discussion:** appropriate **baselines** and **ablation studies**; numerical tables/figures **and** accompanying textual interpretation; important findings and plausible explanations.
  - **Conclusion:** significance and key findings.
- Explain **why** each preprocessing step, feature, and model choice is appropriate. Compare new methods fairly against meaningful baselines.
- **Ablation studies are required**: isolate the contribution of proposed components by removing/replacing them and measuring the effect.

### 11.4 Presentation requirements

- **Maximum 10 minutes**; **every team member must present**.
- Upload the video to **YouTube** (the course slides say to set it **private**; verify that the submitted link remains accessible to graders).
- Submit the URL in a `.txt` file on NTULearn and indicate whether the group agrees to share the presentation with the class. **If no preference is indicated, SHARE is the default.**
- Material after the 10-minute limit will not be graded.

### 11.5 Academic integrity and implementation constraints

- **Do not directly reuse code released by Kaggle participants as the team's solution**; the school explicitly treats this as plagiarism.
- **Acknowledge external code** consulted or adapted as a reference in the report.
- **Do not release the team's project code publicly.** Keep the repository private.
- Any programming language is permitted; **Python is recommended**. Open-source ML toolboxes may be used.
- Other ML techniques and additional data sources are allowed if useful, subject to honest attribution and competition constraints.
- Keep evidence of individual contributions (e.g., version-control history) because the course requires member-level attribution.

### 11.6 Codex-specific execution rules

When proposing or implementing work, Codex must:

1. Prioritize **reproducible baseline comparisons and ablations** alongside leaderboard improvements; a score alone does not satisfy the course report.
2. Preserve **experiment artifacts**: configurations, seeds, metrics, validation predictions, plots/tables, and explanations that can support the final report.
3. Keep a **submission evidence checklist**: Kaggle public score, rank, participant count, relative-rank calculation, and screenshots. Never invent these values.
4. Track **each contributor's work** rather than attributing all results to one person.
5. Avoid copying competition participants' published solutions; document any external references or reusable library dependencies.
6. **Never publish code publicly**, including pushing to a public GitHub repository.
7. Prepare the research outputs so they can be distilled into a **≤10-page AAAI report** and a **≤10-minute, five-presenter video**.
8. Treat **6 November 2026** as the team's preferred internal completion target and **13 November 2026 at 11:59 p.m.** as the school's actual submission deadline.

**Source note:** These school requirements are transcribed/summarized from the NTU course-project slides; any future NTULearn announcements or instructor clarifications should take precedence.
