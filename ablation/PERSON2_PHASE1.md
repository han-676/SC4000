# Person 2: Phase 1 implementation and TC1 checks

Status: Person 2 Phase 1 implementation and TC1 checks completed on 2026-11-03, account `vanthang001`. Ready for Person 1 to merge and freeze. Official training has not started.

## Verified handoff

The repository contains `person2_phase1_handoff_v2.tar.gz` (8 files: region patch, tested source and six logs).
SHA-256: `cbda60c8b608c1aee8c7db990810f85b251b9b0f6c68baccdd5f9218bb1bbfd3`.
The cluster and downloaded archive checksums match. The patch was independently verified to reproduce the archived source from skeleton v0.2.
`person2_region.patch` is also available separately beside this document.

Person 1: verify the archive checksum, extract into a fresh review directory, inspect the complete logs, and merge only the P2 region into your integration source. If P3 edits are already present, apply the region patch rather than replacing the whole source file. Perform the section 7.3 A0 equivalence and merged freeze checks before publishing `frozen_v1.zip`.

```bash
sha256sum person2_phase1_handoff_v2.tar.gz
mkdir person2_review
tar -xzf person2_phase1_handoff_v2.tar.gz -C person2_review
```

The archived full source is the tested P2 development copy. The original `skeleton_v0_2.zip` remains unchanged.

## Completed TC1 checks

All successful checks used Python 3.11.14, Torch 2.14.1+cu126, CUDA 12.6 and the 36-package lock, on a Tesla V100 32 GB.

| Check | Job | Log timestamp | Total / effective parameters (per-fold identity) | Result |
|---|---:|---|---:|---|
| Original A0 | 71946 | 20261103_120850 | 795999 / 795998 | CHECK OK |
| Patched A0 | 71947 | 20261103_121033 | 795999 / 795998 | CHECK OK |
| A1 no cross | 71948 | 20261103_121110 | 795999 / 664924 | CHECK OK |
| A2 no SE | 71949 | 20261103_121145 | 762655 / 762654 | CHECK OK |
| A3 no edges | 71950 | 20261103_121221 | 795999 / 533342 | CHECK OK |

All four patched checks passed forward finiteness, manifest row/permutation equality, config ordering, structural gradient checks and the learning check. Each variant showed only its intended setting difference.
The small check model has fewer parameters than the per-fold identity models because it fits its numeric feature normalizer on the check subset; the table records the published per-fold identity counts.

Unchanged identities across the baseline and patched checks:

- `data_manifest_hash`: `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9`
- `fold_hash`: `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d`
- `eval_hash`: `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a`

Warnings and resolutions:

- Existing Python 3.10.22 environment failed preflight; its activation script was backed up and the locked Python 3.11.14 environment was built in `~/tpu_nlp/venv_hist`.
- Initial baseline job 71945 printed `CHECK OK`, followed by `tcsetattr: Inappropriate ioctl for device`; the wrapper rejected that trailing terminal-cleanup message. Its diagnostic log (`20261103_120050`) is retained.
- Baseline rerun and all patched checks succeeded with `</dev/null`, disabling interactive `srun --pty`. No wrapper or tolerance changes were made.
- Checks are development verification only; their learning scores are not official A-series CV results.

## Starting package and patch

- Base: `skeleton_v0_2.zip`, SHA-256 `0bb5b4c2fa0dc5879145255263aa42f9f91c52b7639ec34f111a7ec3cdad9790`.
- Base source SHA-256: `7ba0feb24aa0f34cfcd64d47ab9bac2a6143861f0a9ca4ffb882fafa5e72099b`.
- Patched source SHA-256: `ee59dfb13d8d0f9fc03b9995a6d70e5a9449283d5934d6b84541eaaaec3416a2`.
- Changes are confined to the P2 region of `tpu_nlp.py`.
- A1: zero-fill the cross half, retaining the 2H merge input. Temperature and cross-half merge weights are inactive.
- A2: existing constructor omits SE when `SELF_ATTN=False`; forward uses `eta = s`. No additional edit needed.
- A3: use `zeros_like(z)` for the neighbour aggregate. The adjacency and preprocessing remain intact; f1 and the neighbour columns of f2 are inactive.

Local verification: archive checksum, Python parsing, P2-only edit boundary, and unchanged evaluation/fold manifests pass.
Torch and NumPy are unavailable on the local interpreter. Gradients and learning checks passed on TC1 as recorded above. Numerical A0 equivalence remains Person 1's merge/freeze responsibility.

## Run on your own TC1 account

Upload the original ZIP and the patched `ablation/tpu_nlp.py` (as `~/person2_tpu_nlp.py`).
Use a fresh development directory. Choose a new directory name if `~/person2_phase1` already exists.

```bash
sha256sum ~/skeleton_v0_2.zip
mkdir ~/person2_phase1
unzip ~/skeleton_v0_2.zip -d ~/person2_phase1
cd ~/person2_phase1/tpu_ablation
sha256sum -c RELEASE_SHA256.txt
```

Provide canonical data at `data/npz/layout/nlp/default/{train,valid,test}/*.npz` and `data/sample_submission.csv`.
Then check the untouched baseline before applying the patch:

```bash
bash setup_env.sh
bash check_variant.sh a0_full </dev/null
```

Stop if either command fails. Baseline source/data/fold/evaluation hashes must equal the published v0.2 identities.
If setup reports a mismatched existing environment, follow its diagnostic rather than changing the lock.

Apply the P2 source to this development copy:

```bash
sha256sum ~/person2_tpu_nlp.py
cp ~/person2_tpu_nlp.py tpu_nlp.py
bash check_variant.sh a0_full </dev/null &&
bash check_variant.sh a1_no_cross </dev/null &&
bash check_variant.sh a2_no_se </dev/null &&
bash check_variant.sh a3_no_edges </dev/null
```

Each check must exit zero and end with `CHECK OK`. The patched source hash must equal the value above across all four checks.
The data, fold and evaluation hashes must still match v0.2. The original `RELEASE_SHA256.txt` will flag the intentional source edit after patching; preserve it as the baseline record.
Report any gradient failure, including `f_out.bias` residue, to Person 1 without changing tolerances.

Expected structural counts per fold (width 30; verify in actual check output, not experimental results):

| Variant | Total | Effective | Intended setting difference |
|---|---:|---:|---|
| a0_full | 795999 | 795998 | none |
| a1_no_cross | 795999 | 664924 | CROSS_ATTN=False |
| a2_no_se | 762655 | 762654 | SELF_ATTN=False |
| a3_no_edges | 795999 | 533342 | USE_EDGES=False |

## Return to Person 1

Send the P2-only source diff against the original ZIP, complete baseline and patched `logs/check_*.log`, observed parameter counts and hashes, and any warnings. Preserve the original ZIP and do not replace it with the patched copy.

Phase 1 finishes only when all four patched checks pass. Person 1 merges P2 and P3, performs A0 equivalence and freeze checks, and publishes `frozen_v1.zip` before official training. Your later training order is A3, A1, A2.
