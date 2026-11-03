# Person 3 progress log (A4 / A5 / A6)

Plan: `P3_PLAN.md` (same folder). Rules: `CLAUDE.md` (repo root). Newest entries at the bottom of the log.
All P3 files live in `ablation/p3/`; P3 runs only `ablation/p3/tpu_nlp.py`.

## Decisions (confirmed by the user, 2026-11-03)
| # | Decision |
|---|---|
| D1 | `num_proj` is built last in `TGraphModel.__init__` (after `f_out`), so A4 shares A0's initial weights |
| D2 | an `encode()` helper: `self.cat(codes)` for A0, `num_proj((code − 1) / 5)` for A4 |
| D3 | default `nn.Linear` init for `num_proj` (from the plan; no custom init) |
| D4 | real config values of −1 also go through `num_proj` (as −0.2); non-configurable nodes stay exactly zero |
| Workspace | local branch `p3/a4-numeric` off `ablation`; no commit or push unless asked |
| Local test | static checks only (no local torch venv); all runtime checks run on TC1 |

## Status
| Step | State |
|---|---|
| 1. Branch `p3/a4-numeric` | done |
| 2. Edit the P3 region | done (`ablation/tpu_nlp.py` lines 398–422, uncommitted) |
| 3. Static checks (compile, diff confined to region, flag reads) | done, all OK |
| 4. Deliverables: `p3_region.patch` + LF `tpu_nlp.py` | done (`p3_out/`) |
| 5. TC1 dev checks (user): a0_full, a4_numeric, a5_no_instnorm, a6_no_padfix | done: all four `CHECK OK` (2026-11-03, jobs 71975–71978) |
| 5b. Reorganised into `ablation/p3/` + `p3_verify.sh`; user runs it on TC1 | done: **`P3 VERIFY OK`** (2026-11-03 15:39–15:44) |
| 6. Send patch + check logs + parameter counts to Person 1 | **next** (draft message below) |
| 7. After the freeze: preflight, then a4 → a5 → a6 with `run_variant.sh` | pending |

## Log
| Date | What | Evidence |
|---|---|---|
| 2026-11-03 | Read the handoff v3.2 in full, the READMEs, the skeleton v0.2 source, the scripts and the release logs; no handoff/source conflict for P3 | `P3_PLAN.md` section 0 |
| 2026-11-03 | Working copy is CRLF; LF-normalised `tpu_nlp.py` = published `source_hash` `7ba0feb2…` = the file in `skeleton_v0_2.zip` | `sha256sum` |
| 2026-11-03 | Branch `p3/a4-numeric` created from `ablation` (`d2a2fc2`) | `git branch` |
| 2026-11-03 | P3 region implemented: `num_proj` built last (only when numeric), `encode()` helper, both forward lines use it; an assert rejects any other `CAT_ENCODING` | diff below |
| 2026-11-03 | Static checks: `py_compile` OK; all lines outside the P3 region identical to v0.2; both marker pairs unchanged; no CR bytes; no trailing whitespace; `INST_NORM` still read only at line 379, `LAYOUT_PAD_FIX` only at 342 (+ print at 936) | local run |
| 2026-11-03 | `p3_out/p3_region.patch` (sha256 `2bc8a9d6…075b`): `patch -p2` on the v0.2 LF `tpu_nlp.py` reproduces `p3_out/tpu_nlp.py` byte for byte | local run |
| 2026-11-03 | Patched dev source sha256 = `57613cf449967fd372347c5d1e8e4e4f50fa348541f6aed54d37fdc96adf64fe` (dev only, not a published identity) | `sha256sum` |
| 2026-11-03 | TC1 layout: no git; the user uploaded the repo files into `~/SC4000` (package in `~/SC4000/ablation`), so they may have CRLF endings. Added `p3_out/expected_sha256.txt` (LF hashes of 18 package files incl. the patched `tpu_nlp.py`); 17 equal `RELEASE_SHA256.txt` of `skeleton_v0_2.zip`, only `tpu_nlp.py` differs (the P3 patch) | local run |
| 2026-11-03 | TC1 dev checks: first round failed (data not inside the package), second round all four `CHECK OK` (jobs 71975–71978) | "Observed TC1 results" below |
| 2026-11-03 | Reorganised: `P3_PLAN.md`, `P3_PROGRESS.md` and `p3_out/*` moved to `ablation/p3/` (`git mv`, staged, not committed); `ablation/tpu_nlp.py` restored to v0.2 (Person 2's file); new `p3/p3_verify.sh` and a 9-file `p3/expected_sha256.txt` | `git status` |
| 2026-11-03 | TC1 run 15:32 stopped at `p3_verify.sh` step 3: the 5 package text files (`fold_manifest.csv`, `env_check.py`, `env_lock.txt`, `check_variant.sh`, `identity_all.sh`) failed sha256; `p3/` own files and `evaluation_manifest.npz` OK. Local review: hash list = official `RELEASE_SHA256.txt`, script logic OK, so the cause is on TC1 (most likely CRLF from a re-upload; awaiting the user's diagnosis output) | TC1 log `p3_verify_20261103_153208.log` |
| 2026-11-03 | **At the user's request, `p3/tpu_nlp.py` line 30 changed to `DATA_DIR = BASE.parent / "data"`** (data is the sibling `ablation/data`). This is outside the P3 region and is dev-only: new dev `source_hash` `4f8411dc21aa9746e1e155d38c84c5bae3deee04c7e5d5a5accdc72b4ef384fe`. Person 1 still gets only `p3_region.patch` (unchanged, `2bc8a9d6…`), which doesn't include this line. `p3_verify.sh` no longer links `data`; it checks `../data` and removes an old `p3/data` link | local `py_compile`, diff vs v0.2 = P3 region + line 30; smoke test steps 1–4 OK |
| 2026-11-03 | Cause of the step-3 failure confirmed: the 5 package files on TC1 hashed to exactly their CRLF versions (`221182d1…`, `d6af4b93…`, `46ea2d8a…`, `de7eb863…`, `e3fda8d3…`). The user stripped CR from these 5 files only (the package `tpu_nlp.py` was not touched) | user's TC1 output |
| 2026-11-03 | **`p3_verify.sh` → `P3 VERIFY OK`** (run 15:39–15:44). [3] 9 × sha256 OK; [4] data `../data/npz_all/npz/…` 198/20/17; [5] ENV OK; [6] `IDENTITY ALL OK`, 21 presets, the 4 hashes identical in all presets, A0/A4/A5/A6 effective counts OK; [7] 4 × `CHECK OK`. Earlier runs 15:29 ×2 (double start) and 15:32 failed at step 3 (CRLF package files) | `p3/logs/p3_verify_20261103_153954.log` |

## Region diff (v0.2 → patched)
```diff
@@ -402,11 +402,19 @@ class TGraphModel(nn.Module):
         self.f_out = nn.Linear(HIDDEN, 1)
+        assert CAT_ENCODING in ("embedding", "numeric"), f"unknown CAT_ENCODING {CAT_ENCODING!r}"
+        # A4: one shared scalar -> CAT_EMB projection for layout and config values (handoff 6.5). Built last, so every
+        # other parameter gets the same initial values as A0 for the same seed; absent in every other variant.
+        self.num_proj = nn.Linear(1, CAT_EMB) if CAT_ENCODING == "numeric" else None
+    def encode(self, codes):
+        """codes 0..6 (= value + 1, after the padding policy) -> (..., CAT_EMB): A0 embedding | A4 num_proj((code - 1) / 5)."""
+        if self.num_proj is None: return self.cat(codes)
+        return self.num_proj(((codes - 1).to(self.num_proj.weight.dtype) / 5).unsqueeze(-1))
     def forward(self, x, op, lay, A, ids, cfg):
         N, K = x.shape[0], cfg.shape[0]
-        static = torch.cat([x, self.op(op), self.cat(lay).reshape(N, -1)], -1)
+        static = torch.cat([x, self.op(op), self.encode(lay).reshape(N, -1)], -1)
         c = torch.zeros(N, K, 18 * CAT_EMB, device=x.device, dtype=static.dtype)
-        c[ids] = self.cat(cfg).reshape(K, len(ids), -1).transpose(0, 1).to(c.dtype)
+        c[ids] = self.encode(cfg).reshape(K, len(ids), -1).transpose(0, 1).to(c.dtype)
```
Why A0 is unchanged: with `CAT_ENCODING="embedding"`, `num_proj` is `None` (no parameter, no RNG draw, no
`state_dict` key) and `encode` returns `self.cat(codes)` on the same tensors as before. The non-configurable rows of
`c` are never written, so they stay exactly 0 in A4 too.

## Layout since 2026-11-03 15:00: everything P3 lives in `ablation/p3/`
Decided with the user: `ablation/tpu_nlp.py` is Person 2's working copy, so P3 never edits or runs it; it is
restored to skeleton v0.2 (`7ba0feb2…`) locally. Every P3 run uses `ablation/p3/tpu_nlp.py`, which is v0.2 + the
P3 region + dev-only `DATA_DIR = BASE.parent / "data"` (sha256 `4f8411dc…`; was `57613cf4…` before the
DATA_DIR line).

`ablation/p3/` contains:
- `P3_PLAN.md`, `P3_PROGRESS.md`
- `tpu_nlp.py`, `p3_region.patch`
- `expected_sha256.txt`: 9 files, paths relative to `p3/`
- `p3_verify.sh`

`p3/tpu_nlp.py` reads the data from the sibling folder `ablation/data` (its line 30). It still finds the manifests
and its logs relative to its own folder, so `p3_verify.sh` links the package's shared, unmodified inputs into `p3/`:
`evaluation_manifest.npz`, `fold_manifest.csv`,
`env_check.py`, `env_lock.txt`, `check_variant.sh`, `identity_all.sh`. Logs go to `p3/logs/`. Nothing outside `p3/`
is changed.

## Next: TC1 verification with `p3/p3_verify.sh` (user)
Upload the local folder `ablation\p3` with WinSCP (Binary mode) to `~/ablation/ablation/p3`. Then on TC1:
```bash
cd ~/ablation/ablation
sed -i 's/\r$//' p3/p3_verify.sh
nohup bash p3/p3_verify.sh > /dev/null 2>&1 &
sleep 5; tail -f $(ls -t p3/logs/p3_verify_*.log | head -1)
```
It must end with `P3 VERIFY OK`. Steps:
1. strip CR from p3's own files;
2. link the shared inputs into `p3/`;
3. 9 × sha256 OK;
4. data 198 / 20 / 17;
5. `ENV OK`;
6. `IDENTITY ALL OK` with the published hashes and the A0/A4/A5/A6 effective counts;
7. four `check_variant.sh` runs (a0_full, a4_numeric, a5_no_instnorm, a6_no_padfix): `CHECK OK`, the four
   hashes, the total/effective counts below, and LEARNS.

| Variant | Total / effective |
|---|---|
| a0_full | 795,999 / 795,998 |
| a4_numeric | 796,007 / 795,978 (inactive `f_out.bias`, `cat.weight`) |
| a5_no_instnorm | 794,975 / 794,974 |
| a6_no_padfix | 795,999 / 795,998 |

Local verification of the script (Windows Git Bash, scratch copy of the v0.2 package with dummy data files):
- `bash -n` OK;
- steps 1–5 behave correctly: CR stripped, 7 links, 9 × OK, data counts, and it stops with exit 1 on a non-matching
  env; the package `tpu_nlp.py` is untouched;
- the step 6/7 parsing patterns, run against the real TC1 logs, classify the four 14:44 logs as OK, the four 14:36
  logs as FAILED, and the pre-data identity log as failing on `data_manifest_hash`.

Then send Person 1 the patch, the four `logs/check_*.log` files and the observed counts.

## Observed TC1 results (development checks on the patched v0.2 copy, not the gate)
Account `giaphuc001`, folder `~/ablation/ablation`. Environment: Python 3.11.14, torch 2.14.1+cu126, `ENV OK`, on a
Tesla V100-PCIE-32GB. Logs are in `ablation/logs/` (local copy, git-ignored).

- The first round (14:36) failed in every variant with `no layout:nlp:default train/test files under …/data`,
  because the data wasn't yet inside the package folder. It was moved to `ablation/ablation/data/npz_all/npz/…`.
- `identity_all_20261103_143429.log` also predates the data: 21 × `IDENTITY OK`, but `data_manifest_hash NOT
  AVAILABLE`. Rerun it before sending to Person 1.
- Second round (14:44–14:46): all four `CHECK OK`.

Identity (all four checks):
- `source_hash 57613cf4…` (patched dev copy)
- `data_manifest_hash 74fea5f4…`, `fold_hash c5fb80bc…`, `eval_hash e1c0a8a5…`: all equal the published v0.2 values

| Variant | Job | Diff vs A0 | Total / effective (every fold) | Inactive | Inactive max | Smallest active \|grad\| sum | `[3]` params | `[5]` |
|---|---|---|---|---|---|---|---|---|
| a0_full | 71975 | none | 795,999 / 795,998 | `f_out.bias` (1) | 5.960e-08 | 6.287e-09 (`blocks.0.T`) | 794,719 | LEARNS |
| a4_numeric | 71976 | `CAT_ENCODING` embedding → numeric | 796,007 / 795,978 | `f_out.bias` (1), `cat.weight` (28) | 5.960e-08 | 2.028e-10 (`blocks.1.T`) | 794,727 | LEARNS |
| a5_no_instnorm | 71977 | `INST_NORM` True → False | 794,975 / 794,974 | `f_out.bias` (1) | 5.960e-08 | 1.016e-10 (`blocks.0.T`) | 793,695 | LEARNS |
| a6_no_padfix | 71978 | `LAYOUT_PAD_FIX` True → False | 795,999 / 795,998 | `f_out.bias` (1) | 5.960e-08 | 2.581e-09 (`blocks.0.T`) | 794,719 | LEARNS |

(Job ids are from each log's `srun: job … has been allocated resources` line.)

Other observations:
- **a0_full matches Person 1's v0.2 reference log.** Same inactive max (5.960e-08), same smallest active sum
  (6.287e-09, `blocks.0.T`), same `[3]` count. Learning-check τ differs only in the 2nd decimal, which is expected
  GPU non-determinism.
- **a6 `[2]`** prints `(LAYOUT_PAD_FIX=False; OK)`, as predicted (it describes the raw data).
- **a5 memory** is 19.9 KB per node × config (others 23.0); configs per step are still 64 for the largest graph.
- **The 150-step quick-check τ values are not results** and must not be read as variant effects.

**Warning for Person 1 (tolerance headroom, `ACTIVE_MIN`).** The smallest active gradient is the cross-attention
temperature `blocks.*.T`:
- a5_no_instnorm: 1.016e-10, only 1.6 % above `ACTIVE_MIN=1e-10`;
- a4_numeric: 2.028e-10, about 2× above it.

These checks pass, but a different GPU, or the freeze run, could fall under the threshold, purely from a tiny-but-real
gradient on `T`. This is the counterpart of the known `f_out.bias` headroom note (README deviation 6). Per the
rules, we don't change the tolerance; Person 1 decides.

## Draft message to Person 1 (step 6)
```text
P3 phase 1 (A4/A5/A6) - development checks on skeleton v0.2 + P3 region, account giaphuc001

Patch: p3_region.patch (P3 region only, lines 398-422; sha256 2bc8a9d6...075b), branch p3/a4-numeric.
  - num_proj = nn.Linear(1, CAT_EMB) built last in TGraphModel.__init__, only when CAT_ENCODING == "numeric"
  - encode(codes): self.cat(codes) (A0) | num_proj((code - 1) / 5) (A4), used for layout and config slots
  - non-configurable nodes keep the exact zero config vector; downstream sizes unchanged
  - A5/A6: no code (INST_NORM read only in Block.__init__, LAYOUT_PAD_FIX only in Normalizer.layout_codes)
Dev source = v0.2 + this patch (sha256 57613cf4...), run as p3/tpu_nlp.py. In the second run its line 30 was changed
locally to DATA_DIR = BASE.parent / "data" (data folder location only; dev source_hash 4f8411dc...). That line
is NOT part of the patch.
data_manifest 74fea5f4..., fold c5fb80bc..., eval e1c0a8a5... (= v0.2)
Env: Python 3.11.14, torch 2.14.1+cu126, ENV OK, V100-PCIE-32GB

check_variant.sh, all CHECK OK in both runs (14:44 jobs 71975-71978 with 57613cf4; 15:41-15:44 with 4f8411dc):
                     total / effective    inactive
  a0_full            795,999 / 795,998    f_out.bias
  a4_numeric         796,007 / 795,978    f_out.bias, cat.weight (28)
  a5_no_instnorm     794,975 / 794,974    f_out.bias
  a6_no_padfix       795,999 / 795,998    f_out.bias
identity_all.sh: IDENTITY ALL OK (21 presets, data_manifest_hash present)

Warnings:
  - ACTIVE_MIN headroom: smallest active |grad| sum is blocks.*.T: a5 1.016e-10, a4 2.028e-10 (threshold 1e-10).
    Passes, but could fail on another run/GPU; not changed locally - your call.
  - f_out.bias inactive max 5.960e-08 in all four (same as your v0.2 log).
Attached: p3_region.patch; from p3/logs/: p3_verify_20261103_153954.log, identity_all_20261103_153958.log,
check_a0_full_20261103_154111.log, check_a4_numeric_20261103_154224.log,
check_a5_no_instnorm_20261103_154304.log, check_a6_no_padfix_20261103_154341.log.
```
