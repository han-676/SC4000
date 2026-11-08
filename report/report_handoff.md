# Report handoff — TPU layout ranking

**As of 2026-11-08.** The layout part of the report is complete and internally consistent. The tile part still needs writing. Three files make up the handoff: the **LaTeX source** (`report_sc4000.tex`), a **two-column PDF** (`report_sc4000_full.pdf`), and this note.

## What's in the report now

- **Front matter:** abstract, intro (1.1 Competition/Challenges, 1.2 What We Did, 1.3 Roles table, 1.4 Leaderboard result with the real submission screenshot).
- **Methodology 3.1–3.9:** problem/data, why a GNN/TGraph, preprocessing, model, baseline, training, hardware fitting, tile placeholder (3.8), use of existing work. Includes the 3-way model-comparison table.
- **Two drawn architecture diagrams** (layer by layer, not text):
  - Figure 2 — final model (TGraph): MLP → *residual block ×2* (InstanceNorm → GraphSAGE sum-agg+L₂ → SE attention → cross-config attention → GELU+residual) → mean pool → linear.
  - Figure 3 — baseline: same skeleton, residual GraphSAGE block with **no norm, no attention** (what the ablation removes).
- **Results 4.1–4.6:** main CV table, two-phase setup, width/depth study, ablation (with the per-fold figure embedded), pruning study, discussion.
- Conclusion + references.

## Key numbers

- **Main CV (Kendall τ):** nlp:random 0.911 · nlp:default 0.558 · xla:random 0.429 · xla:default 0.394.
- **Baseline → final (nlp:default):** 0.473 (3 folds, 50 ep) → 0.558 (5 folds, 100 ep).
- **Width/depth:** 256/depth-2 used; wider (512) or deeper (3–4) gains only +0.008–0.012 τ at up to 3× time / 2× memory. LR swept, 10⁻³ kept.
- **Ablation (τ @50 ep):** final 0.533; −cross-attn 0.490, −SE 0.524, numeric-enc 0.491, −inst-norm 0.492.
- **Pruning:** 1 hop best and cheapest (0.473, 5 s/ep, 2.1 GB); deeper = up to 5× time / 7× memory for no gain.
- **Kaggle (all 5 collections, tile included):** public **0.69644**, private **0.71890** → **rank 18 of 617 (top 2.9%)**, late submission.

## Tile status

The Kaggle **result already includes tile**, so the leaderboard/result sections carry no "pending" mark. What is still missing is the **tile model write-up**: §3.8 (features, model, loss, training, its validation score), the tile row in the data table, and confirming no external code was used for it. These spots are flagged with amber "TILE — TO BE COMPLETED" notes.

## Still open (owners)

1. **Tile model section** (§3.8) + tile data row — tile owner.
2. **Two roles** in Table 1 (Pham Gia Phuc, Luu Nguyen Ngoc Anh) — marked `[TODO: confirm role]`.
3. *(Optional)* retrain the final model with a true 50-epoch schedule for a cleaner ablation reference.

## Conflicts checked and resolved

- Width/depth & pruning use **5 folds** (not 3) — the two-phase note was reworded so it no longer says the baseline tuning used three folds.
- The ablation runs at **50 epochs** throughout (variants and final-model reference), confirmed from the ablation logs (`ablation_results/`); the 100-epoch main result (0.558) is a separate, longer run and not directly comparable to the ablation's 0.533.
- **Epoch counts are now consistent:** baseline width/depth tuning (§4.3), ablation (§4.4) and pruning (§4.5) all use 50 epochs; 100 epochs (150 for XLA) applies only to the main/final-model result (§4.2). §4.3 (tuning, on the baseline) and §4.4 (ablation, on the final model) are separate studies.
- Chu Gia Han's "learning-rate study" role now has a matching one-line mention in §4.3.
- Abstract no longer claims tile is "not included" — only that its write-up is pending.

## The two PDFs

- **`report_sc4000_full.pdf`** — this two-column draft, generated here. Readable and complete for the layout work; use it to review and share.
- **Official AAAI typeset** — compile `report_sc4000.tex` in Overleaf (AAAI 2025 template + `aaai25.sty/.bst` + `report_sc4000.bib`). The generated PDF and the LaTeX hold the same content; the LaTeX is the editable source teammates work in.
