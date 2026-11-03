# Ablation progress: layout:nlp:default (Person 1)

The handoff (`TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`, the updated version from `main`) is the agreed plan. This
file records what has actually happened and the decisions taken.

## Person 2 Phase 1 handoff (2026-11-03)

P2 implemented A1/A3 and verified A2, editing only the P2 region. Baseline A0 passed (job 71946); patched A0/A1/A2/A3 all passed (jobs 71947–71950) on `vanthang001`'s V100 account. Patched source hash: `ee59dfb13d8d0f9fc03b9995a6d70e5a9449283d5934d6b84541eaaaec3416a2`. Data/fold/evaluation hashes below are unchanged.

Handoff: `person2_phase1_handoff_v2.tar.gz`, SHA-256 `cbda60c8b608c1aee8c7db990810f85b251b9b0f6c68baccdd5f9218bb1bbfd3`. It includes the region patch, tested source and all six check logs, including the initial terminal cleanup failure. See `PERSON2_PHASE1.md` for full evidence and merge instructions. Next: P1 integrates P2/P3, runs freeze checks and publishes frozen v1. Official training has not started.

## Published baseline identities (skeleton v0.2; unchanged ZIP)
| Identity | Value |
|---|---|
| `source_hash` | `7ba0feb24aa0f34cfcd64d47ab9bac2a6143861f0a9ca4ffb882fafa5e72099b` (v0 / v0.1: `6a9cb963e922…`) |
| `data_manifest_hash` | `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9` |
| `fold_hash` | `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d` |
| `eval_hash` | `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a` |

## Log
| Date | Step | Evidence |
|---|---|---|
| 2026-11-02 | Data: 198 train + 20 valid + 17 test nlp:default graphs, from the Kaggle competition zip | `data/npz_all/npz/layout/nlp/default` |
| 2026-11-02 | Manifests: `MANIFEST OK`, 218 graphs, 42 families, folds 43/43/43/45/44, input width 30 in every fold | job 71766 |
| 2026-11-02 | A0 GPU check `CHECK OK` (V100, torch 2.5.1) | job 71770 |
| 2026-11-02 | `skeleton_v0.zip` (sha256 `765d1b29…55c3f`), tag `skeleton-v0` | superseded |
| 2026-11-02 | Review F1–F7: F2–F7 fixed | `REVIEW_RESPONSE_skeleton_v0.md` |
| 2026-11-02 | `skeleton_v0_1.zip` (sha256 `8f7e5f5a…49d6b2`), tag `skeleton-v0.1` | superseded |
| 2026-11-02 | `main` gained the historical LFS archive and the updated handoff v3.2 (#34–#35); merged into `ablation` | merge `0a1045a` |
| 2026-11-02 | Historical archive and source verified, compared with the ablation source | `SOURCE_COMPARISON.md` |
| 2026-11-02 | `Sizer.k` restored to the historical `max(1, …)`; environment locked to the historical freeze (torch 2.14.1+cu126); `setup_env.sh` no longer overwrites an existing `activate_env.sh` | this commit |
| 2026-11-02 | Manifest regenerated from scratch under the historical env: all 16 arrays and `fold_manifest.csv` identical, same `eval_hash` / `fold_hash` | job 71798, `release_logs/skeleton_v0_2/ab_manifest_verify_71798.out` |
| 2026-11-02 | A0 GPU check under torch 2.14.1+cu126: `CHECK OK`; `f_out.bias` \|grad\| 6.0e-8 vs `INACTIVE_ATOL` 1e-7 | `logs/check_a0_full_20261102_182820.log` |
| 2026-11-02 | `skeleton_v0_2.zip` released (sha256 `0bb5b4c2fa0dc5879145255263aa42f9f91c52b7639ec34f111a7ec3cdad9790`), tag `skeleton-v0.2` | `release_logs/skeleton_v0_2/` |
| 2026-11-02 | Re-verified from a fresh unpack of `skeleton_v0_2.zip`, after confirming `ablation` contains all of `main` (`b96f971`): `RELEASE_SHA256` OK, `ENV OK`, `IDENTITY ALL OK`, `WRAPPER TESTS OK`, manifest regenerated and identical (job 71868, `MANIFEST REPRODUCED`), A0 `CHECK OK` (`f_out.bias` 5.96e-8) | `~/rerun_v0_2/` |

## Decisions
### F1: authoritative A0 source — resolved by evidence
- The historical `layout_nlp_default/tpu_nlp.py` (sha256 `1707c7c4…`) was recovered from the LFS archive and
  compared with the ablation source (`SOURCE_COMPARISON.md`).
- The model, data pipeline, loss and optimiser are byte-identical; the folds are identical for 218/218 graphs.
- The only non-protocol difference (the `Sizer.k` floor) has been restored to the historical line. Every remaining
  difference is a planned protocol change from the handoff.
- **Consequence:** the ablation source *is* the historical implementation plus the planned protocol changes. A0 is
  still rerun and is the only reference for A1–A6; 0.557888 is audit context only.

### Open
- `f_out.bias` gradient residue has ~1.7× headroom under `INACTIVE_ATOL=1e-7`. If a freeze check fails only on it,
  the team decides on the tolerance; do not change it locally.
