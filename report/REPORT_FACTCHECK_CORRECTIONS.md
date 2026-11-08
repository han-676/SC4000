# Report Correction Guide — "Ranking TPU Compiler Configurations with GNNs"

> Historical review notes, superseded by `report_handoff.md` and the current
> `report_sc4000_full.tex` as of 2026-11-09. Do not apply the suggestions below
> as a current checklist: they include outdated ablation/protocol statements,
> a citation-year recommendation that does not account for the 2025 journal
> publication, and a GPU-memory claim that confuses baseline and full models.
> Tile is now written and the final CSV is identified; exact inference
> reproduction remains open as documented in the current handoff.

Fact-check of the report against the three **sources of truth**, with each change scoped so it
does **not** force edits elsewhere unless noted.

**Sources of truth**
- **Kaggle competition** — *Google – Fast or Slow? Predict AI Model Runtime*
  (overview / data / evaluation / leaderboard pages, read live).
- **TGraph** — Khizbullin et al., **arXiv:2405.16623** (the real TGraph paper).
- **TpuGraphs dataset** — Phothilimthana et al., **arXiv:2308.13490**.

> ⚠️ Note on the source list itself: **arXiv:2308.13490 is the TpuGraphs *dataset* paper, not TGraph.**
> The real TGraph paper is **arXiv:2405.16623**. The report already cites both correctly — this note is
> just so the source list is labelled right.

---

## A. REQUIRED — conflicts with a source of truth

### A1. TGraph citation year: **2025 → 2024**  *(hard error)*
- **Problem:** The report cites **"Khizbullin et al. 2025"** throughout. arXiv:2405.16623 was
  **submitted 26 May 2024**, revised Nov 2024. The year is **2024**.
- **Fix:** Replace every `Khizbullin et al. 2025` / `(2025)` with `2024`, including the References entry
  (`... Pugh, D. R. 2024. ... Preprint arXiv:2405.16623.`).
- **Where it appears:** Abstract, §1.2, §2 (Related Work), Tables 4–5 captions/text, §4.2, References, §5.
- **Ripple check:** Pure find-and-replace of the year string. Affects **nothing else** — scores,
  arXiv ID, and author list stay as they are. Change all occurrences together for consistency.

---

## B. RECOMMENDED — accuracy / precision (not strictly source-conflicts)

### B1. §3.1 "140 **numeric** features" → "140 features"
- **Problem:** Kaggle Data page: `node_feat` is shape `(n, 140)`, but indices **134–139 are the
  categorical `layout_minor_to_major` indices**, not numeric. Your own §3.4 already says "**134 numeric**
  node features," so §3.1 contradicts §3.4.
- **Fix (local to §3.1 only):** "Every node has **140 features (134 numeric; indices 134–139 are the six
  categorical layout-order indices)**."
- **Ripple check:** The dimensionality **140 is correct** — do **not** touch §3.4, §3.8, or the tile
  "140 node features" sentence; they are already consistent with this wording.

### B2. "the winning solution" → soften
- **Problem:** §1.2 calls TGraph "the winning solution." The TGraph paper never claims this one model won;
  its acknowledgments say the work was *"supported by the prizes of the 1st and 2nd winning places."*
- **Fix (local to §1.2):** e.g. "…TGraph, the method behind the competition's **1st- and 2nd-place
  solutions**…".
- **Ripple check:** One-sentence reword; nothing downstream depends on the word "winning."

### B3. Make the per-collection model structure explicit *(matches TGraph — see below)*
- **What TGraph actually does (arXiv:2405.16623):**
  - §2.4.2: *"We train separate model instances for all collections"* — and explicitly finds
    *"separate models perform better than a joint model."* → **one model per collection, not joint.**
  - §2.4.3 + §2.5.3: each collection = **top-4 folds of a 20-fold CV, scores averaged** (a 4-fold ensemble).
  - Evaluated **separately** per collection (Table 2 per-collection τ).
  - **Tile** = same architecture but **late fusion** (vs early join), 17.5 epochs (vs 750–1000), scored by
    **M_tile (K=5)**, not Kendall's τ.
- **Your report already matches this** (four layout models + separate tile model; §3.6 averages "the best
  four fold models"). The only risk is wording: **"trained it on all four layout collections"** (§1.2) can
  be misread as *one joint model*.
- **Fix (local to §1.2):** "…trained **a separate model (a four-fold ensemble) on each of the four layout
  collections**, each evaluated independently; a separate model handles the tile collection."
- **Keep as-is (your own design choice, correctly stated):** your **tile** model follows the **TpuGraphs**
  early-join GraphSAGE design — this differs from TGraph's late-fusion tile model. That is fine and already
  stated in §3.8; do **not** rewrite it to claim it is "TGraph's tile model."

### B4. Table 2 (per-collection graph counts) — add a source
- **Status:** These counts (207/20/17, 198/20/17, 69/7/8, 61/7/8; tile 5709/676/844) are **not** on any
  Kaggle page and **not** in the TpuGraphs paper, which gives only totals + an "80-10-10 split by graphs."
  Partial checks: NLP total **207+20+17 = 244 matches** the paper's Table 1; tile **validation 676 matches**
  the paper exactly; but XLA:default sums to **76 vs the paper's 78**, and the tile total (7,229) ≈ but
  ≠ the paper's ~6,988.
- **Fix:** State these are **your own counts of the provided `.npz` files**, and cite that, so a reviewer
  does not go looking for them in the dataset paper.

### B5. Team count 616 vs 617 — leave "617", know the caveat
- Kaggle's Overview "About" panel says **616 Teams**; the **leaderboard lists 617 rows**. Your "617"
  matches the leaderboard, so it is defensible — just be aware Kaggle itself is inconsistent. No change needed.

---

## C. ADDITION — "fits a 16 GB T4 on a Kaggle notebook"

- **Supported by your own numbers:** Table 6 shows the final model peaks at **~2.1 GB** GPU memory
  (width 256, depth 2, nlp:default); even width 512 is 4.2 GB, and Table 8's 5-hop pruning is only 14.6 GB
  — all **within a 16 GB T4**. Data engineering already fits the 174 GB collection into **9 GB RAM**, within a
  Kaggle notebook's ~29 GB.
- **Suggested text (add to §3.7 "Fitting the Data to the Hardware"; optionally one clause in the Abstract):**
  > "The final model's peak GPU memory is ≈2.1 GB (Table 6), so although we trained on a 32 GB V100, the
  > whole pipeline also runs end-to-end inside a free **16 GB T4 Kaggle notebook**."
- **Scope / ripple check:** Purely **additive**. Keep the existing "one NVIDIA V100 (32 GB)" line — that is
  the hardware you *used*; the T4 is a "**also fits**" claim, not a restatement of the training hardware.
  **Do not** change the V100 numbers, the 6-hour-job statement, or Tables 6/8.
- **Honesty check:** This is **your own engineering claim**, not from a source of truth. Phrase it as "fits
  within" (memory-based, which your tables prove) rather than "we ran it on a T4" — unless you have actually
  executed the full pipeline on a Kaggle T4, in which case say so.

---

## D. VERIFIED CORRECT — do **not** change

All of the following were checked against the sources and are accurate:

| Item | Verified against |
|---|---|
| 5 collections; names `layout:{nlp,xla}:{random,default}` + `tile:xla` | Kaggle overview/data |
| Final score = **average across all 5 collections** | Kaggle evaluation |
| Layout metric = **Kendall's τ** | Kaggle evaluation |
| Tile metric **`2 − min_{i∈K} yᵢ / min_{i∈A} yᵢ`**, top-5 (K=5) | Kaggle evaluation (verbatim) |
| Node features = **140-dim** | Kaggle data |
| Layout config = **18 values / configurable node**, range **{−1,…,5}** (−1 padding) | Kaggle data |
| Tile config = **24-dim** | Kaggle data |
| Layout config node-level, tile config graph-level | Kaggle data |
| TGraph τ: **0.971 / 0.563 / 0.684 / 0.479** (Table 5) | TGraph Table 2 (0.9713/0.5628/0.6840/0.4785) |
| TpuGraphs baseline τ: **0.58 / 0.30 / 0.19 / 0.12** | TGraph Table 2 |
| Architecture: one-hop pruning, shared categorical embedding (−1 pad), instance norm, SE attention, cross-config attention | TGraph §2.2–§2.3 |
| **Public 0.69644 → rank 18 of 617 (top 2.9%)** | Live public leaderboard (slots between #17 0.69998 and #18 0.69570); 18/617 = 2.9% |

**One observation (optional to address):** the private score **0.71890 would rank ~#2** on the private
leaderboard (between #1 0.72608 and #2 0.71466), while you report rank 18 from the *public* board. Reporting
the public rank for a late submission is the honest choice (private scores are visible after close), but the
18th-public / 2nd-private gap is striking — a one-line note would pre-empt a skeptical reader.
