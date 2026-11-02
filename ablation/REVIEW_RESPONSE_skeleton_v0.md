# Response to the skeleton v0 review (F1–F7)

**Result:** F1–F7 are resolved and verified. The current release is `skeleton_v0_2.zip`; v0 and v0.1 are kept
unchanged and are superseded.
- **F1:** resolved after `main` gained the historical LFS archive.
- **F4:** now locks the historical environment.
- **Source:** the `Sizer.k` floor was restored to the historical line, so `source_hash` changed.
- **Manifests:** unchanged and reproduced bit-for-bit under the historical environment, so `data_manifest_hash`,
  `fold_hash` and `eval_hash` are unchanged.

| Identity | Value |
|---|---|
| `skeleton_v0_2.zip` sha256 | `0bb5b4c2fa0dc5879145255263aa42f9f91c52b7639ec34f111a7ec3cdad9790` |
| `source_hash` | `7ba0feb24aa0f34cfcd64d47ab9bac2a6143861f0a9ca4ffb882fafa5e72099b` |
| `data_manifest_hash` | `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9` |
| `fold_hash` | `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d` |
| `eval_hash` | `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a` |

## F1: source provenance (resolved)
- **v0.1 state:** the historical source had not been found on TC1 or in any branch, so F1 was recorded as pending.
- **Then:** `main` gained `outputs/teammate_handoff_20261024.tar.gz` (Git LFS) and the updated handoff (#34–#35),
  which `ablation` has merged.
- **Verified:**
  - archive sha256 `355f3618…a9ad`;
  - all 138 files match its internal manifest;
  - historical `tpu_nlp.py` sha256 `1707c7c4…f1fe`;
  - historical mean τ 0.557888 from its 5 done files.
- **Compared** function by function (`SOURCE_COMPARISON.md`):
  - the model, data pipeline, loss and optimiser are byte-identical;
  - the folds are identical for 218/218 graphs;
  - the one non-protocol difference, the `Sizer.k` floor (`max(min(2, c), …)` in v0 / v0.1), is restored to the
    historical `max(1, …)`. It was inert on this data: every graph gets 64 configs per step either way;
  - every other difference is a planned protocol change.
- **The handoff copy** in `ablation/` is now byte-identical to main's updated v3.2; README and `PROGRESS.md` agree
  with it.

## F2: `train_fold.sh` propagates failures
- **Change:** a `case` on the Python exit code. 0 → next fold or end of lane; 3 → resubmit the same fold; anything
  else → `FAILED`, `exit $code`, nothing submitted. Every `sbatch` goes through `submit()` (line 21), which exits 4 if
  the submission is rejected. No `set -e`, so exit 3 is still captured.
- **Verified:** `bash tests/test_wrappers.sh`:
  - crash (exit 1) → exit 1, 0 submissions;
  - killed (exit 137) → exit 137, 0 submissions;
  - exit 3 → resubmits fold 2;
  - exit 0 → submits fold 1;
  - last fold → nothing submitted;
  - rejected sbatch after exit 0 or exit 3 → exit 4.
  The pre-fix `train_fold.sh` from `673f424` fails the two crash cases (exit 0).

## F3: `check_variant.sh` fails when the check fails
- **Change:**
  - `set -o pipefail` (line 5) and one `LOG` variable.
  - Before any GPU allocation, `env_check.py` and `--stage identity` run on the login node, so an invalid variant or
    environment fails fast (line 10).
  - The srun exit code is returned.
  - After exit 0, the last non-empty line of the log, with carriage returns stripped (`srun --pty` writes CRLF), must
    be `CHECK OK` (line 19).
  - `--pty` is used only when there is a terminal.
- **Verified:** `tests/test_wrappers.sh` cases:
  - invalid variant → exit 1 before srun;
  - env mismatch → exit 1;
  - srun failure → exit 1;
  - Python failure → exit 1;
  - exit 0 without `CHECK OK` → exit 1;
  - CRLF log ending in `CHECK OK` → exit 0.

  The pre-fix script fails all five failure cases.
- **Real run:** `bash check_variant.sh a0_full` → exit 0, `logs/check_a0_full_20261102_171703.log`.

## F4: pinned and verified environment
- **Change:**
  - `env_lock.txt` is the historical `environment_freeze.txt` from the archive (36 packages: torch 2.14.1+cu126,
    numpy 2.2.6, pandas 2.3.3, scipy 1.15.3). Python is not recorded there; we use 3.11.14 (module `python/3.11`).
  - v0.1 had pinned the environment of jobs 71766 / 71770 (torch 2.5.1+cu121, numpy 2.4.6, pandas 3.1.0,
    scipy 1.17.1). It was replaced so that A0 runs on the same software as the historical model.
  - `env_check.py` compares Python, torch's CUDA build (12.6) and all 36 pinned versions.
  - `setup_env.sh` reuses an existing `~/tpu_nlp/activate_env.sh` only if it passes the check. On a mismatch it stops
    **without overwriting it**. Without one, it builds `~/tpu_nlp/venv_hist`.
  - `check_variant.sh`, `run_variant.sh` and `make_release.sh` run `env_check.py` first.
- **Verified:**
  - a mismatched existing `activate_env.sh` (torch 2.5.1) → `ENV FAILED`, file left untouched, exit 1;
  - fresh build → `ENV OK`, and the venv equals the freeze exactly (`pip freeze` diff empty);
  - rerun → reused, `ENV OK`;
  - the manifest regenerated under the historical env is identical (job 71798);
  - A0 `CHECK OK` under torch 2.14.1+cu126 (`logs/check_a0_full_20261102_182820.log`).

## F5: returned source verified against `source_hash`
- **Change:**
  - `package_results.sh` (line 16) refuses unless the sha256 of `tpu_nlp.py`, `evaluation_manifest.npz` and
    `fold_manifest.csv` each equals `source_hash` / `eval_hash` / `fold_hash` in `experiment.json`.
  - `ablation_table.py` (line 72) refuses an archive whose shipped `tpu_nlp.py` differs from its `source_hash`. It
    also verifies every `MANIFEST.txt` entry, both sha256 and size (line 75).
- **Verified** on synthetic smoke-test results (code-path test only):
  - untouched source → packaged;
  - source +1 byte → `REFUSED: tpu_nlp.py sha256 4217c34b… != experiment.json source_hash 6f02513a…`, exit 1;
  - untouched archives → analysed;
  - one flipped byte in an archive's `tpu_nlp.py` → `tpu_nlp.py sha256 differs from experiment.json source_hash`,
    exit 1.

## F6: manifest instructions
- **Change:** in `README.md`:
  - the manifests are marked "already generated (job 71766)" (line 10);
  - the instructions for Persons 2 and 3 say not to run `manifest.sh` (line 78);
  - the Person 1 sequence no longer contains it;
  - regeneration has its own protocol-owner section (line 90): it creates a new package identity and is only allowed
    before publication or after a formal invalidation.

## F7: `run_variant.sh` submission failures
- **Change:**
  - `LANES` must be 1 or 2 (line 9).
  - The env check and prepare must pass before any submission.
  - Each `sbatch` is checked; a rejected one prints which lane was not submitted and exits 3 (line 17).
  - The job id of each submitted lane is printed.
  - The script exits non-zero if no job was submitted (line 21).
  - The final `squeue` can no longer turn a failure into success.
- **Verified:** tests "sbatch rejected" → exit 3, "LANES=3" → exit 2, "prepare fails" / "env mismatch" → exit 1 with
  0 submissions. The pre-fix script returned 0 for three of these.

## Verification checklist (review section 5), run on TC1, 2026-11-02 (re-run for v0.2 under torch 2.14.1+cu126)
| Step | Command | Result |
|---|---|---|
| 5.1 static | `bash -n *.sh tests/*.sh`; `py_compile` of the 3 Python files | all OK; exactly 2 marked regions; only `Sizer.k` changed in `tpu_nlp.py` (restored to the historical line; new `source_hash` `7ba0feb2…`) |
| 5.2 env + identities | `bash setup_env.sh`; `bash identity_all.sh` | `ENV OK`; 21 × `IDENTITY OK`; `IDENTITY ALL OK`, 4 distinct hash lines |
| 5.3 failure propagation | `bash tests/test_wrappers.sh` | 18/18 PASS, `WRAPPER TESTS OK` (pre-fix wrappers: 11 FAIL) |
| 5.4 A0 check + release | `bash check_variant.sh a0_full`; `bash make_release.sh skeleton_v0_2 <logs>` | exit 0, log ends `CHECK OK` (torch 2.14.1+cu126); every shipped file covered by `RELEASE_SHA256.txt` |

## Release contents (review section 4)
`skeleton_v0_2.zip` contains:
- the source, both manifests, `env_lock.txt` + `env_check.py`, the handoff (main's updated v3.2), README, PROGRESS,
  `SOURCE_COMPARISON.md` and all scripts and tests;
- `release_logs/`:
  - `ab_manifest_71766.out` (`MANIFEST OK`);
  - `ab_manifest_verify_71798.out` (manifest reproduced under the historical env);
  - `check_a0_full_20261102_182820.log` (A0 `CHECK OK`, torch 2.14.1);
  - `identity_all_*.log` (CPU identity validation, 21 presets).

Training has not started. Nothing published was deleted or overwritten.
