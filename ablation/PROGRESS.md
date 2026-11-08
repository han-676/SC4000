# Ablation progress: layout:nlp:default (Person 1)

**Main consolidation status (2026-11-09):** all eight mandatory runs are
complete and verified; see `results/README.md` and `../report/analysis/ablation/`.
The dated chronology below records earlier release-development states.
References to removed skeletons, patches and logs are historical and can be
retrieved from the original `ablation` branch history.

The handoff (`TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`, the updated version from `main`) is the agreed plan. This
file records what has actually happened and the decisions taken.

## Frozen v2 (2026-11-04)
Package: `frozen_v2.zip`, SHA-256 `fa91d6d9a56427b54b60e5b85a0f7cf75457814c60bc9b38bd9b69216ef43931`, tag `frozen-v2`. Verified from a fresh extraction: `RELEASE_SHA256` OK, `ENV OK`, `IDENTITY ALL OK` (18 presets), A0 `CHECK OK` with the four hashes below (job 72199).

A3 is removed: no `USE_EDGES`, no A3 presets or accounting, message passing unconditional (`A3_REMOVAL.md`). 8 mandatory runs, 18 presets. P2's official order is A1 → A2. Frozen v1 is preserved as history; its logs do not certify v2. Official training has not started.

| Identity | Value |
|---|---|
| `source_hash` | `b15b0032af61f9315d94f55bdb10a2b218f3e8c982495aaa77a1ae91c0bdb0e3` |
| `data_manifest_hash` | `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9` |
| `fold_hash` | `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d` |
| `eval_hash` | `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a` |

Results from a fresh candidate directory built from commit `9f75260` (`release_logs/frozen_v2/`; Tesla V100-PCIE-32GB, torch 2.14.1+cu126). Every step passed on its first run:
- `check_freeze_v2.sh` exit 0: `ENV OK`, `SCOPE OK`, `MODEL STRUCTURE OK` (equivalent to frozen v1 with edges enabled; manifests and environment unchanged), `WRAPPER TESTS OK`, `IDENTITY ALL OK` (18 presets, 4 distinct hash lines).
- `A0 UNCHANGED` (job 72198, skeleton v0.2 `7ba0feb2…` vs v2 `b15b0032…`, one allocation on TC1N01): scores and parameters after one step differ by 0.00e+00.
- 10 full GPU checks, all `CHECK OK`, all on TC1N01, each with a diff of exactly its preset keys:

| Variant | Job | Total / effective | Inactive \|grad\| max | Smallest active \|grad\| sum |
|---|---:|---|---|---|
| a0_full | 72186 | 795,999 / 795,998 | 5.960e-08 | 6.287e-09 |
| a0_seed1 | 72187 | 795,999 / 795,998 | 5.960e-08 | 2.104e-09 |
| a0_seed2 | 72188 | 795,999 / 795,998 | 5.960e-08 | 2.633e-10 |
| a1_no_cross | 72189 | 795,999 / 664,924 | 5.960e-08 | 1.652e-05 |
| a2_no_se | 72190 | 762,655 / 762,654 | 5.960e-08 | 2.786e-08 |
| a4_numeric | 72191 | 796,007 / 795,978 | 5.960e-08 | 2.028e-10 |
| a5_no_instnorm | 72193 | 794,975 / 794,974 | 5.960e-08 | 1.016e-10 |
| a6_no_padfix | 72194 | 795,999 / 795,998 | 5.960e-08 | 2.581e-09 |
| a1_no_cross_seed1 | 72195 | 795,999 / 664,924 | 5.960e-08 | 1.130e-05 |
| a4_numeric_seed1 | 72196 | 796,007 / 795,978 | 5.960e-08 | 9.649e-10 |

## Frozen v1 (2026-11-04; historical scope including A3)
Package: `frozen_v1.zip`, SHA-256 `f83457e08a23981a3f60385c29bc71111dc53ece4e050066064f18747972f08f`, tag `frozen-v1`. Verified from a fresh unpack: `RELEASE_SHA256` OK, `IDENTITY ALL OK`, A0 `CHECK OK` with the four hashes below (job 72144).

Skeleton v0.2 + `person2_region.patch` + `p3/p3_region.patch`. Patch order does not matter (same result both ways) and all changed lines are inside the two marked regions. Official training has not started.

| Identity | Value |
|---|---|
| `source_hash` | `d614b5e3d98bb65ffa460788e3950d40d480d2fbd480c433da975931409c99f0` |
| `data_manifest_hash` | `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9` |
| `fold_hash` | `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d` |
| `eval_hash` | `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a` |

Section 7.3 results (`release_logs/frozen_v1/`; Tesla V100-PCIE-32GB, torch 2.14.1+cu126, `ENV OK`):
- `IDENTITY ALL OK`: 21 presets, 4 distinct hash lines. `WRAPPER TESTS OK`.
- `A0 UNCHANGED` (job 72139, v0.2 `7ba0feb2…` vs v1 `d614b5e3…`, same GPU on TC1N05): scores and parameters after one step differ by 0.00e+00.
- 11 full GPU checks, all `CHECK OK`, each with a diff of exactly its preset keys:

| Variant | Job | Total / effective | Inactive \|grad\| max | Smallest active \|grad\| sum |
|---|---:|---|---|---|
| a0_full | 72128 | 795,999 / 795,998 | 5.960e-08 | 6.287e-09 |
| a0_seed1 | 72141 | 795,999 / 795,998 | 5.960e-08 | 2.104e-09 |
| a0_seed2 | 72130 | 795,999 / 795,998 | 5.960e-08 | 2.633e-10 |
| a1_no_cross | 72131 | 795,999 / 664,924 | 5.960e-08 | 1.652e-05 |
| a2_no_se | 72132 | 762,655 / 762,654 | 5.960e-08 | 2.786e-08 |
| a3_no_edges | 72133 | 795,999 / 533,342 | 5.960e-08 | 2.927e-09 |
| a4_numeric | 72134 | 796,007 / 795,978 | 5.960e-08 | 2.028e-10 |
| a5_no_instnorm | 72135 | 794,975 / 794,974 | 5.960e-08 | 1.016e-10 |
| a6_no_padfix | 72136 | 795,999 / 795,998 | 5.960e-08 | 2.581e-09 |
| a3_no_edges_seed1 | 72137 | 795,999 / 533,342 | 5.960e-08 | 1.440e-09 |
| a4_numeric_seed1 | 72138 | 796,007 / 795,978 | 5.960e-08 | 9.649e-10 |

First-attempt failures, kept in the logs and not caused by the source:
- `a0_seed1` job 72129 was cancelled mid-run by a cancel issued under the `giahan001` account (Slurm state `CANCELLED by 33918`), after its gradient check had passed. The cause of the cancel is not known. Rerun as job 72141 with the same source hash: `CHECK OK`.
- A0 dump job 72127 found no data because the check's `data` symlink landed inside the zip's empty `data/` folder. Symlink fixed; rerun as job 72139.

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
- `ACTIVE_MIN=1e-10` headroom: `a5_no_instnorm` passes at 1.016e-10 (1.6 % above the threshold), `a4_numeric` at 2.028e-10, `a0_seed2` at 2.633e-10 (`blocks.*.T`, reproduced exactly at the freeze). A preflight failure on only this check goes to the team; do not change the tolerance locally.
