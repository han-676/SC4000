# Person 1 Skeleton v0: Review Feedback and Required Fixes

**Reviewed branch:** `ablation`  
**Reviewed commits:** `421a68b`, `673f424`  
**Reviewed package:** `ablation/` for `layout:nlp:default`  
**Protocol:** `TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md`

## 1. Outcome

The branch is a substantial and mostly well-structured skeleton v0. It contains the expected training source, immutable
identity mechanism, evaluation/fold manifests, variant presets, runner scripts, structural checks, result packaging,
rescoring and statistical analysis.

It is **not ready for official training or frozen-v1 publication yet**. Resolve the source-provenance decision and the
runner/check failure-propagation issues first. Persons 2 and 3 should not train from this branch. A1, A3 and A4 being
unfinished inside their marked regions is expected at the skeleton-v0 stage.

## 2. Evidence already verified

- Python source files parse successfully.
- All shell files pass `bash -n` syntax validation.
- `fold_manifest.csv` contains 218 unique graphs, 42 families and five folds with 43, 43, 43, 45 and 44 graphs.
- No family is intentionally split across folds by the recorded manifest.
- The committed hashes match the commit message:
  - `source_hash`: `6a9cb963e922b2140be8ef0b68a00cd5bd0d908267aba95fb1fb89da256b75db`
  - `eval_hash`: `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a`
  - `fold_hash`: `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d`
- The manifest metadata records the intended collection, seeds, folds, deduplication, pruning, evaluation row counts
  and fixed TTA policy.
- Commit `673f424` reports `MANIFEST OK` from job `71766` and an A0 GPU `CHECK OK` from job `71770`.

The local review environment did not contain NumPy/Torch, the dataset or a GPU, so the cluster runtime checks were not
re-executed during this review. Preserve and publish the cluster logs as part of the skeleton handoff.

## 3. Required fixes before skeleton v0 is distributed

### F1 — Resolve the NLP-default source-provenance contradiction

**Priority:** blocking scientific decision

The handoff says the historical NLP-default source exists at:

```text
teammate_handoff_20261024/layout_nlp_default/
```

The new `README.md` instead says that source was unavailable and that `tpu_nlp.py` was derived from the XLA-default
script. Rerunning A0 makes comparisons within this new study internally paired, but it does not prove that the new A0
is the exact implementation that produced the historical NLP-default score of 0.558.

**Required action:**

1. Search the original cluster account, teammate handoff folder, shared drive and any result archive once more for the
   historical NLP-default `tpu_nlp.py`.
2. If it is found, compare it with the new A0 implementation and use it as the starting source unless the team records
   a reason not to.
3. If it cannot be recovered, obtain an explicit team decision to use the XLA-derived reconstruction.
4. Update both the handoff and README so they state the same fact. If reconstruction is accepted, state clearly:
   - A0 is rerun and is the only reference for A1–A6;
   - 0.558 is historical context only;
   - absolute comparison between the reconstructed A0 and the historical model is not a controlled ablation.
5. If resolving this changes preprocessing, folds, evaluation-row construction or A0 model behavior, regenerate and
   revalidate the manifests from a clean unpublished package before distributing skeleton v0.

**Acceptance criteria:** there is no contradiction between the handoff and README, and the team has a written decision
about the authoritative A0 source.

### F2 — Propagate training failures from `train_fold.sh`

**Priority:** blocking engineering fix

`train_fold.sh` handles Python exit code `0` (fold finished) and `3` (planned resume). For every other code, the script
falls through and exits successfully. Consequently, a Python exception can appear as a successful SLURM job, while the
fold chain silently stops.

**Required behavior:**

```text
Python exit 0  -> submit the next fold, or finish the lane
Python exit 3  -> resubmit the same fold
Any other code -> print a clear failure and exit with that same non-zero code
sbatch failure -> exit non-zero; never report that the chain continued
```

Implement this with an explicit `case` or final `else`. Check every `sbatch` return code. Do not add `set -e` in a way
that prevents the script from capturing Python exit code `3`.

**Acceptance criteria:** a deliberately failing training command makes the wrapper and SLURM job fail non-zero, and no
successor is submitted. Exit code `3` still resubmits the same fold.

### F3 — Make `check_variant.sh` fail when the underlying check fails

**Priority:** blocking engineering fix

The current command is piped through `tee` without pipeline failure propagation. If `srun` or Python fails, `tee` can
still return zero, making the wrapper appear successful.

**Required action:**

- Enable `set -o pipefail` before the pipeline.
- Store the log filename in one variable.
- Return non-zero when `srun`/Python returns non-zero.
- After a zero exit, require the log to contain a terminal `CHECK OK`; otherwise return non-zero.
- Continue preserving the complete log.

**Acceptance criteria:** an invalid variant, missing environment, failed assertion or failed `srun` makes
`check_variant.sh` return non-zero. A valid check returns zero only when the log ends with `CHECK OK`.

### F4 — Pin and verify the software environment

**Priority:** required for controlled experiments

`setup_env.sh` currently installs the latest available Torch, NumPy, pandas and SciPy. Teammates can therefore receive
different versions even though only one model component is supposed to change.

**Required action:**

1. Record the exact versions used for jobs `71766` and `71770`, including Python, Torch, CUDA reported by Torch, NumPy,
   pandas and SciPy.
2. Add an environment lock or exact `==` versions to `setup_env.sh`. Do not guess versions; use the versions from the
   environment that passed A0.
3. Make setup/preflight print the versions and compare them with the published expected versions.
4. Do not silently reuse an existing `~/tpu_nlp/activate_env.sh` unless its versions pass that comparison.
5. Include the version record in `skeleton_v0.zip`, `frozen_v1.zip` and the release checksum list.

**Acceptance criteria:** all three accounts print the same expected versions before their variant checks begin.

### F5 — Verify the returned source against `experiment.json["source_hash"]`

**Priority:** required audit fix

Result archives include `tpu_nlp.py`, but neither result packaging nor analysis currently proves that this file matches
the `source_hash` recorded when training started. If the working source is edited after training, the wrong source can
be packaged without rejection.

**Required action:**

- In `package_results.sh`, compute SHA-256 of the current `tpu_nlp.py` and refuse packaging unless it equals the
  experiment's `source_hash`.
- In `ablation_table.py`, locate the `tpu_nlp.py` shipped beside each result and refuse the archive unless its SHA-256
  equals that archive's `experiment.json["source_hash"]`.
- Continue verifying `fold_manifest.csv` and `evaluation_manifest.npz` as already implemented.
- Prefer also verifying every entry in `MANIFEST.txt` when loading an archive.

**Acceptance criteria:** modifying the packaged source by one byte makes packaging or analysis refuse the result.

### F6 — Correct the manifest instructions

**Priority:** documentation fix before handoff

The manifests are already committed and immutable, while the README still tells Person 1 to run `sbatch manifest.sh`.
The stage correctly refuses when either manifest already exists, so following the README now produces an expected
failure that looks like a setup problem.

**Required action:**

- State that job `71766` already generated the published skeleton manifests.
- Remove `sbatch manifest.sh` from the normal instructions for Persons 2 and 3 and from the current post-generation
  Person 1 sequence.
- Keep regeneration instructions in a separate protocol-owner section. State that regeneration creates a new package
  identity and must happen only before publication or after formally invalidating the previous package.

**Acceptance criteria:** a teammate following the README never attempts to regenerate a shipped manifest.

### F7 — Make initial job submission failures visible

**Priority:** engineering hardening

`run_variant.sh` does not stop if an `sbatch` call inside its lane loop fails; the final `squeue` can make the wrapper
return success. This is particularly important because TC1 has a low submitted-job limit.

**Required action:** validate `LANES`, fail immediately on any `sbatch` error, print the submitted job ID, and return
non-zero if no job was submitted.

**Acceptance criteria:** a rejected submission causes `run_variant.sh` to fail non-zero and print which lane was not
submitted.

## 4. Required skeleton-v0 handoff artifacts

After F1–F7 are resolved, publish all of the following together:

1. `skeleton_v0.zip`, generated from the reviewed source.
2. SHA-256 of `skeleton_v0.zip`.
3. The four identities printed by the package:
   - `source_hash`
   - `data_manifest_hash`
   - `fold_hash`
   - `eval_hash`
4. The complete A0 `check_variant.sh a0_full` log ending in `CHECK OK`.
5. The manifest-generation log ending in `MANIFEST OK`, or an audit note identifying job `71766` and its retained
   log location.
6. The CPU identity-validation log available at this stage.
7. The pinned environment/version record.
8. The approved commands and role messages for Persons 2 and 3.

The Git branch is useful for review, but it is not by itself the phase-complete handoff. The release archive and its
published identities are the artifacts Persons 2 and 3 should use.

## 5. Verification checklist after the fixes

Run these in order on TC1. Do not begin A0–A6 training during this verification.

### 5.1 Static checks

```bash
bash -n *.sh
python -m py_compile tpu_nlp.py ablation_table.py compare_a0.py
```

Confirm there are exactly two teammate-owned edit regions and no architecture edits outside them.

### 5.2 Environment and identities

```bash
bash setup_env.sh
bash identity_all.sh
```

Expected results:

- `ENV OK` with the published exact versions;
- all 21 presets print `IDENTITY OK`;
- `IDENTITY ALL OK`;
- the four non-variant identities are consistent across presets.

### 5.3 Failure-propagation tests

Verify safely, without starting a real training run:

- an invalid variant makes `check_variant.sh` non-zero;
- a simulated Python training failure makes `train_fold.sh` non-zero and submits no successor;
- a simulated/rejected `sbatch` makes `run_variant.sh` non-zero;
- a check log without `CHECK OK` is rejected.

Record the commands and outputs in the review response.

### 5.4 A0 check and release

```bash
bash check_variant.sh a0_full
bash make_release.sh skeleton_v0
sha256sum ~/skeleton_v0.zip
```

Expected results:

- A0 ends with `CHECK OK`;
- the release archive includes the handoff, README, source, scripts, both manifests and environment lock;
- `RELEASE_SHA256.txt` covers every shipped non-data file;
- the published archive checksum and four identity hashes are copied into the handoff message.

## 6. What Persons 2 and 3 should do after acceptance

Only after the corrected skeleton release is published:

- Person 2 edits only the P2 region and returns the A0/A1/A2/A3 check outputs, region diff and parameter counts.
- Person 3 edits only the P3 region and returns the A0/A4/A5/A6 check outputs, region diff and parameter counts.
- Neither person starts official training from skeleton v0 or a locally patched copy.
- Person 1 merges both region diffs, performs all frozen-v1 checks, compares A0 v0 versus v1, and publishes
  `frozen_v1.zip` before any official run begins.

## 7. Copy-paste task for Person 1's AI

```text
Read PERSON1_SKELETON_V0_REVIEW_FEEDBACK.md and
TPUGRAPHS_ABLATION_TEAM_HANDOFF_v3_2.md completely before editing.

Fix F1–F7 without implementing the P2 or P3 marked regions and without changing the experimental protocol based on
scores. Preserve all A0 defaults unless resolving F1 establishes a different authoritative historical source. If F1
would change A0 or manifest construction, stop and report the source comparison before rebuilding anything.

For each fix, provide:
1. the exact files and lines changed;
2. why the change satisfies the stated acceptance criteria;
3. the commands used to verify it;
4. the complete relevant output or log path;
5. the final skeleton_v0.zip checksum and the four published identity hashes.

Do not start official A0–A6 training. Do not edit outside Person 1's ownership except to update the shared handoff and
README consistently. Do not delete or overwrite published manifests or result folders silently.
```

