# Ablation progress: layout:nlp:default (Person 1)

The handoff (`TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`) is the agreed plan and is not edited mid-phase. This file
records what has actually happened and the decisions taken.

## Published identities (unchanged since skeleton v0)
| Identity | Value |
|---|---|
| `source_hash` | `6a9cb963e922b2140be8ef0b68a00cd5bd0d908267aba95fb1fb89da256b75db` |
| `data_manifest_hash` | `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9` |
| `fold_hash` | `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d` |
| `eval_hash` | `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a` |

## Log
| Date | Step | Evidence |
|---|---|---|
| 2026-11-02 | Data: 198 train + 20 valid + 17 test nlp:default graphs, from the Kaggle competition zip | `data/npz_all/npz/layout/nlp/default` |
| 2026-11-02 | Manifests: `MANIFEST OK`, 218 graphs, 42 families, folds 43/43/43/45/44, input width 30 in every fold | job 71766, `logs/ab_manifest_71766.out` |
| 2026-11-02 | A0 GPU check `CHECK OK` (V100); `f_out.bias` \|grad\| 4.8e-8 vs `INACTIVE_ATOL` 1e-7 | job 71770, `logs/ab_check_a0_full_71770.out` |
| 2026-11-02 | `skeleton_v0.zip` built (sha256 `765d1b29…55c3f`); branch `ablation`, tag `skeleton-v0` | superseded by skeleton v0.1, see below |
| 2026-11-02 | Review of skeleton v0 (F1–F7). F2–F7 fixed in the scripts, README, `ablation_table.py` and the new env lock; `tpu_nlp.py` and the manifests unchanged, so all four identities are unchanged | `REVIEW_RESPONSE_skeleton_v0.md` |
| 2026-11-02 | `skeleton_v0_1.zip` released (sha256 `8f7e5f5a35a374c85ac92c8f331c03b279b5346dc21840a1a6daae698f49d6b2`); A0 check through the fixed `check_variant.sh`: exit 0, `CHECK OK` | `logs/check_a0_full_20261102_171703.log`; tag `skeleton-v0.1` |

## Open decisions
### F1: authoritative A0 source (team decision required before the freeze)
- **Fact:** the historical nlp:default `tpu_nlp.py` (the 0.558 run, said by the handoff to be in
  `teammate_handoff_20261024/layout_nlp_default/`) was not found on Person 1's TC1 account, in any branch of
  `han-676/SC4000` (`main`, `tile`, `thang/reorganize`, `ablation`) or anywhere else that account can read.
  Other users' home directories are not readable.
- **Current source:** a reconstruction from the layout:xla:default cluster script (see README).
- **Needed:** Persons 2 and 3 check their accounts, drives and archives for `teammate_handoff_20261024/`.
  - If it is found: Person 1 compares it with this source before the freeze.
  - If it is not found: the team approves the reconstruction explicitly. Then A0 is rerun and is the only
    reference for A1–A6, 0.558 is historical context only, and an absolute comparison with the historical model is
    not a controlled ablation.
- **Decision:** _pending_ (record who approved, the date, and which option).
