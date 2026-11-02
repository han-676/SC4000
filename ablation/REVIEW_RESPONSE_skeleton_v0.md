# Response to the skeleton v0 review (F1–F7)

**Result:** F2–F7 are fixed and verified. F1 still needs a team decision; it is recorded as pending in `README.md` and
`PROGRESS.md`. `tpu_nlp.py` and both manifests are **unchanged**, so the four published identities are unchanged.
The new release is `skeleton_v0_1.zip`. The old `skeleton_v0.zip` is kept as it was, never overwritten.

| Identity | Value |
|---|---|
| `skeleton_v0_1.zip` sha256 | `8f7e5f5a35a374c85ac92c8f331c03b279b5346dc21840a1a6daae698f49d6b2` |
| `source_hash` | `6a9cb963e922b2140be8ef0b68a00cd5bd0d908267aba95fb1fb89da256b75db` |
| `data_manifest_hash` | `74fea5f402028e06845d41140d4090764df8c2e0bb7c9a256160f9ef306e28f9` |
| `fold_hash` | `c5fb80bca4d678b7c970c3122ca1c34392db65d01c19068f90711fc9feff0d9d` |
| `eval_hash` | `e1c0a8a58e397759422ee0e395fd3fcb86bf8a1377f586fe1771ae117a20007a` |

## F1: source provenance (open, team decision)
- **Searched:**
  - Person 1's TC1 home and every directory that account can read (`/tc1home/UG`, `/tc1apps`, `/tmp`, depth 4) for
    `teammate_handoff*`, `tpu_nlp_default` and `layout_nlp_default`;
  - every branch of `han-676/SC4000`: `main`, `tile`, `thang/reorganize` (only renames the nlp:random Kaggle
    notebook) and `ablation`.
- **Not found.** Other users' home directories are not readable.
- **Changed:** `README.md` "Status of the source" (line 25) now states the reconstruction and the three required
  statements: A0 is the only reference; 0.558 is context only; the absolute comparison is not a controlled ablation.
  `PROGRESS.md` holds the decision record.
- **Not changed:** the handoff. It is the agreed plan, and rewriting its line 170 before the team decides would
  record a decision that has not been made. Once decided, the decision goes in `PROGRESS.md`; the handoff can get an
  addendum if the team wants one.
- **Needed from the team:** Persons 2 and 3 search their accounts and drives for `teammate_handoff_20261024/`.
  - Found: Person 1 compares it with this source before the freeze; any change to A0 or the manifests means a new
    package.
  - Not found: written approval of the reconstruction in `PROGRESS.md`.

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
- **Recorded:** the environment that ran jobs 71766 and 71770 was unchanged since before both jobs: the last install,
  kaggle, finished at 16:14; job 71766 started at 16:20. Versions:
  - Python 3.11.14 (module `python/3.11`);
  - torch 2.5.1+cu121, CUDA 12.1, cuDNN 90100;
  - numpy 2.4.6, pandas 3.1.0, scipy 1.17.1.
- **Change:**
  - `env_lock.txt` is the full `pip freeze` (58 packages).
  - `setup_env.sh` installs from the lock (line 12) and ends with `env_check.py` (line 19). That check compares
    Python, torch's CUDA build and every pinned version, so an existing venv is repaired and verified, never trusted.
  - `check_variant.sh`, `run_variant.sh` and `make_release.sh` all run `env_check.py` first.
  - The lock and the check ship in the release and are covered by `RELEASE_SHA256.txt`.
- **Verified:** `bash setup_env.sh` → `ENV OK` (58 pinned packages); a mismatch makes `run_variant.sh` and
  `check_variant.sh` fail (tests).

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

## Verification checklist (review section 5), run on TC1, 2026-11-02
| Step | Command | Result |
|---|---|---|
| 5.1 static | `bash -n *.sh tests/*.sh`; `py_compile` of the 3 Python files | all OK; exactly 2 marked regions; `tpu_nlp.py` unchanged (`source_hash` as published) |
| 5.2 env + identities | `bash setup_env.sh`; `bash identity_all.sh` | `ENV OK`; 21 × `IDENTITY OK`; `IDENTITY ALL OK`, 4 distinct hash lines |
| 5.3 failure propagation | `bash tests/test_wrappers.sh` | 18/18 PASS, `WRAPPER TESTS OK` (pre-fix wrappers: 11 FAIL) |
| 5.4 A0 check + release | `bash check_variant.sh a0_full`; `bash make_release.sh skeleton_v0_1 <4 logs>` | exit 0, log ends `CHECK OK`; zip with 25 files covered by `RELEASE_SHA256.txt` |

## Release contents (review section 4)
`skeleton_v0_1.zip` contains:
- the source, both manifests, `env_lock.txt` + `env_check.py`, the handoff, README, PROGRESS and all scripts and
  tests;
- `release_logs/`:
  - `ab_manifest_71766.out` (`MANIFEST OK`);
  - `ab_check_a0_full_71770.out` (first A0 check);
  - `check_a0_full_20261102_171703.log` (A0 check through the fixed `check_variant.sh`);
  - `identity_all_20261102_171534.log` (CPU identity validation).

Training has not started. Nothing published was deleted or overwritten.
