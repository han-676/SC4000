# Person 3 plan: A4 (`a4_numeric`), A5 (`a5_no_instnorm`), A6 (`a6_no_padfix`)

Status: **approved 2026-11-03 (D1 last, D2 `encode()` helper, branch `p3/a4-numeric`, static checks only, so
the section 4 item 2 CPU test is skipped). Implemented; track progress in `P3_PROGRESS.md`. Since 2026-11-03 15:00 all P3 files live in `ablation/p3/`
and TC1 verification uses `p3/p3_verify.sh`, which supersedes the `~/p3_dev` commands in section 5.** Base: skeleton v0.2
(`source_hash 7ba0feb2…`, zip sha256 `0bb5b4c2…`). Plan follows handoff v3.2, sections 6.5–6.7, 7.2, 8–11.

## 0. Pre-coding findings (conflict check)
No conflict between the handoff and the source affects Person 3. What I checked:

| Handoff item | Source (skeleton v0.2) | Verdict |
|---|---|---|
| `CAT_ENCODING="embedding"` default, read but unused (7.1 item 10) | line 53; read nowhere else | OK |
| Presets `a4_numeric` / `a5_no_instnorm` / `a6_no_padfix` (7.1 item 2) | lines 82–84 | OK |
| A4 inactive = `f_out.bias` + `cat.weight` (29) (6.7) | `INACTIVE_EXTRA["a4_numeric"]`, line 102 | OK |
| P3 region covers `TGraphModel.__init__` / `forward` (7.1 item 11) | lines 398–414 | OK |
| A5: `INST_NORM=False` → identity, norm not built, −512 per block (6.6, 6.7) | `Block.__init__` line 379 only; identity log 794,975 = 795,999 − 1,024 | OK, no code needed |
| A6: `LAYOUT_PAD_FIX=False` → padding keeps raw 0 (6.6) | `Normalizer.layout_codes` lines 342–345 only (+ a `stage_check` print) | OK, no code needed |
| Values −1..5 "after padding policy" = `code − 1` (6.5) | model receives codes = value + 1 for both `lay` and `cfg` | OK |

Non-blocking issues to note:
1. **CRLF in the Windows checkout.** `ablation/tpu_nlp.py` hashes to `3a0644ee…` locally, but `7ba0feb2…` (the
   published value) after stripping `\r`. The same applies to `fold_manifest.csv`. The release zip is byte-identical
   to the published files. Work from LF content only.
2. **Documented P1 deviations** (in `ablation/README.md`, not conflicts): `run_variant.sh` defaults to one fold lane;
   parameter counts are stored per fold.
3. `SC4000/` is an untracked, stale clone of `main` inside the repo. It is unrelated to this work. Remove it, or
   add it to `.git/info/exclude`: your call.

## 1. A4 design (P3 region only)
Contract (6.5): `"numeric"` → value = `(code − 1) / 5` ∈ {−0.2, 0, 0.2, …, 1.0}. One shared `num_proj =
nn.Linear(1, CAT_EMB)` with bias maps each scalar to 4 channels, for the 6 layout slots of every node and the 18
config slots of every configurable node. It is built only when numeric. Non-configurable nodes keep the exact zero
config vector, and every downstream size stays the same.

Proposed region (a sketch for review, **not applied**):
```python
class TGraphModel(nn.Module):
    # >>> P3 REGION A4: TGraphModel.__init__ / forward (numeric encoding, num_proj) >>>
    def __init__(self, n_num):
        super().__init__()
        self.cat = nn.Embedding(NUM_CAT, CAT_EMB); self.op = nn.Embedding(128, OP_EMB)
        self.f_in = ...                                   # unchanged
        self.blocks = ...                                 # unchanged
        self.f_out = nn.Linear(HIDDEN, 1)
        assert CAT_ENCODING in ("embedding", "numeric"), CAT_ENCODING
        # A4: built last, so every other parameter gets the same initial values as A0 for the same seed
        self.num_proj = nn.Linear(1, CAT_EMB) if CAT_ENCODING == "numeric" else None
    def encode(self, codes):
        """codes 0..6 (= value + 1) -> (..., CAT_EMB): A0 embedding, or A4 num_proj((code - 1) / 5)."""
        if self.num_proj is None: return self.cat(codes)
        return self.num_proj(((codes - 1).to(self.num_proj.weight.dtype) / 5).unsqueeze(-1))
    def forward(self, x, op, lay, A, ids, cfg):
        N, K = x.shape[0], cfg.shape[0]
        static = torch.cat([x, self.op(op), self.encode(lay).reshape(N, -1)], -1)
        c = torch.zeros(N, K, 18 * CAT_EMB, device=x.device, dtype=static.dtype)
        c[ids] = self.encode(cfg).reshape(K, len(ids), -1).transpose(0, 1).to(c.dtype)
        ...                                               # rest unchanged
    # <<< P3 REGION <<<
```

**Decisions for you to confirm:**
- **D1. `num_proj` is registered last** (after `f_out`). `nn.Embedding` and `nn.Linear` init consume the torch RNG.
  Building `num_proj` earlier would shift the initial values of `f_in`, `blocks` and `f_out` in A4 relative to A0.
  Built last, A4 and A0 start from identical weights for every shared parameter under the same `TRAIN_SEED`, which
  keeps the comparison as close to "one change" as possible. The handoff doesn't require this, but it costs nothing.
- **D2. A helper `encode()`** instead of duplicating the two forward lines under an `if`. With `num_proj is None` it
  calls exactly `self.cat(codes)` on the same tensors, so A0 runs the same ops. The alternative is to keep the
  original two lines verbatim under `if self.num_proj is None:` and add an `else:` branch. That is more lines but
  textually identical for A0.
- **D3. Default `nn.Linear` init** for `num_proj` (weight and bias ~ U(−1, 1) for fan-in 1). The contract doesn't
  specify an init; adding a custom one would be an extra design choice.
- **D4.** Real config entries with value −1 also go through `num_proj` (as −0.2). They are real slots of configurable
  nodes, not padding. Only non-configurable nodes stay zero, as the contract says.

Unchanged by construction: opcode embedding, numeric node features and `ADD_CFG_FLAG` (`x`), `f_in` width
(`n_num + 16 + 24·4`), blocks, pooling and loss. In A4, `cat.weight` still exists but is never used, so its grad is
`None`: the check accepts that, and AdamW skips it.

**Expected A4 accounting** (input width 30, all folds): `param_count_total` 796,007; inactive `f_out.bias` (1) +
`cat.weight` (28); `param_count_effective` 795,978. In the check's `[3]` line: 794,727 (A0 shows 794,719 there).

## 2. A5 and A6: verification only, no code
- **A5:** `INST_NORM` is read only in `Block.__init__` (line 379). `InstanceNorm` init uses ones/zeros, so it consumes
  no RNG, and all other initial weights equal A0's. The forward becomes `z = e`. Not part of `manifest_meta`, the
  sizer or the normaliser. Expected: total 794,975, effective 794,974, inactive `f_out.bias` only.
- **A6:** `LAYOUT_PAD_FIX` is read only in `Normalizer.layout_codes` (line 342) and a `stage_check` print. False →
  padding slots stay raw 0 → code 1. Config codes and the model are unchanged, and it is not part of
  `manifest_meta`, so manifest validation still passes. Expected: total 795,999, effective 795,998. The check's `[2]`
  line still reads "slots beyond tensor rank that are 0: 100.00% (LAYOUT_PAD_FIX=False; OK)", because it describes
  the raw data.
- After coding, I re-run the grep to confirm the P3 edit adds no new read of either flag.

## 3. Where the edit happens (needs your choice)
**Recommended:** a local branch `p3/a4-numeric` off `ablation`, editing only the P3 region of `ablation/tpu_nlp.py`.
The deliverable is `p3_region.patch` from `git diff` (LF content; touches only lines 398–414), plus an LF copy of
the patched `tpu_nlp.py`. No commit or push unless you ask.

## 4. Local checks (before TC1; no data, no training)
1. **Static:** `py_compile`; `diff -u` of v0.2 (from the zip) vs patched shows hunks only between the P3 markers;
   the two marker lines are unchanged; the file has LF endings.
2. **Optional CPU synthetic test** (needs your OK: a throwaway Python 3.11 venv in the scratchpad with CPU torch
   2.14.1, numpy 2.2.6, pandas 2.3.3 and scipy 1.15.3, ~250 MB). A harness loads the original and the patched
   source with `runpy` under `--stage identity`, which needs no data, and checks on a random small graph:
   - A0 patched vs original: identical `state_dict` keys, shapes and values, and identical scores and gradients
     (`torch.equal` on CPU);
   - A4: parameter names = A0 names + `num_proj.weight`/`num_proj.bias`, and the shared parameters' init equals
     A0's (D1);
   - A4: the config columns of the `f_in` input are exactly 0 on non-configurable rows, and layout/config columns
     equal `num_proj((code−1)/5)`;
   - A4 after one backward pass: `cat.weight.grad is None`, and `num_proj` grads are non-zero;
   - `--stage identity` for all 21 presets → `IDENTITY OK`, with the A4 counts from section 1.

## 5. TC1 development checks (handoff 7.2; development only, not the gate)
Set up a dev copy separate from the official folder:
```bash
mkdir -p ~/p3_dev && cd ~/p3_dev && unzip -q ~/skeleton_v0_2.zip      # -> ~/p3_dev/tpu_ablation
cd ~/p3_dev/tpu_ablation && sed -i 's/\r$//' *.sh tests/*.sh
rmdir data && ln -s ~/tpu_ablation/data data                         # reuse the uploaded data
sha256sum tpu_nlp.py                                                 # 7ba0feb2… before patching
patch -p2 < ~/p3_region.patch && sha256sum tpu_nlp.py                # new hash: expected for a dev copy
bash identity_all.sh                                                 # IDENTITY ALL OK (CPU, login node)
bash check_variant.sh a0_full
bash check_variant.sh a4_numeric
bash check_variant.sh a5_no_instnorm
bash check_variant.sh a6_no_padfix
```
Optional, a strong proof that A0 is unchanged (the same test P1 runs at the freeze, 7.3):
```bash
srun -p UGGPU-TC1 --qos=normal --gres=gpu:1 --mem=32G --time=00:30:00 bash -c \
 "source ~/tpu_nlp/activate_env.sh && cd ~/tpu_ablation && python tpu_nlp.py --stage a0dump --out ~/a0_v0.pt && \
  cd ~/p3_dev/tpu_ablation && python tpu_nlp.py --stage a0dump --out ~/a0_p3.pt && python compare_a0.py ~/a0_v0.pt ~/a0_p3.pt"
# expected last line: A0 UNCHANGED
```
(This assumes `~/tpu_ablation` holds the unpatched v0.2 at this point.)

**Expected check output, per variant.** The four hashes print on every run. On the patched copy, `source_hash`
≠ `7ba0feb2…` (expected); the other three must equal the published values.

| Variant | `[0]` setting diff | total / effective (each fold) | `[4]` inactive list | other lines |
|---|---|---|---|---|
| a0_full | none | 795,999 / 795,998 | `f_out.bias (1)` | `[2]` 100.00% (LAYOUT_PAD_FIX=True; OK); `[5]` LEARNS; `CHECK OK` |
| a4_numeric | `CAT_ENCODING: embedding → numeric` | 796,007 / 795,978 | `f_out.bias (1)`, `cat.weight (28)` | inactive max ≈ 1e-8–1e-7 (f_out.bias residue; `cat.weight` has no grad); `CHECK OK` |
| a5_no_instnorm | `INST_NORM: True → False` | 794,975 / 794,974 | `f_out.bias (1)` | `CHECK OK` |
| a6_no_padfix | `LAYOUT_PAD_FIX: True → False` | 795,999 / 795,998 | `f_out.bias (1)` | `[2]` … (LAYOUT_PAD_FIX=False; OK); `CHECK OK` |

The `[5]` learning τ values and the `[6]` speed figure are whatever the run prints. I won't predict them. If a
check fails **only** on `f_out.bias` exceeding 1e-7, report it to Person 1 and don't change the tolerance (README
deviation 6).

**Send to Person 1:** `p3_region.patch`, the four `logs/check_*.log` files, the parameter counts above as observed,
and any warnings.

## 6. After the freeze (official runs from `frozen_v1.zip` only)
Preflight (handoff 8 + phase 3): unzip `frozen_v1.zip` to `~/tpu_ablation`, run `sed -i 's/\r$//' *.sh tests/*.sh`,
then `bash setup_env.sh` (ENV OK). Run `bash check_variant.sh a0_full`, then `a4_numeric`, `a5_no_instnorm` and
`a6_no_padfix`. All four hashes must equal Person 1's published frozen values; otherwise stop. Then send the
preflight message (handoff section 9 template).

Run order, one variant at a time (1 running + 2 submitted jobs per user):
```bash
cd ~/tpu_ablation && bash run_variant.sh a4_numeric    # prepare -> fold chain ab_a4_numeric_f0..f4
bash status.sh a4_numeric                              # repeat until "a4_numeric: 5/5 folds done"
bash package_results.sh a4_numeric                     # -> ~/result_a4_numeric.zip + sha256; upload + status message (section 10)

bash run_variant.sh a5_no_instnorm && bash status.sh a5_no_instnorm   # only after a4 shows 5/5
bash package_results.sh a5_no_instnorm

bash run_variant.sh a6_no_padfix && bash status.sh a6_no_padfix       # only after a5 shows 5/5
bash package_results.sh a6_no_padfix
```
Nothing is deleted, filtered or rerun without telling Person 1. Optional `_seed1`/`_seed2` repeats only with
Person 1's written authorisation.

## 7. Order of work once you approve
1. Branch `p3/a4-numeric`, edit the P3 region (D1–D4 as confirmed).
2. Static checks plus the grep re-check of `INST_NORM` / `LAYOUT_PAD_FIX` reads.
3. Optional CPU synthetic test (if approved).
4. Produce `p3_region.patch` + LF `tpu_nlp.py`, and hand you the section-5 commands.
5. After your TC1 checks: help read the logs and draft the message to Person 1.
