# Person 3 progress log (A4 / A5 / A6)

Plan: `P3_PLAN.md`. Rules: `CLAUDE.md`. Newest entries at the bottom of the log.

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
| 5. TC1 dev checks (user): a0_full, a4_numeric, a5_no_instnorm, a6_no_padfix | **next: user runs on TC1** (commands below) |
| 6. Send patch + check logs + parameter counts to Person 1 | pending |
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

## Next: TC1 development checks (user)
Upload `p3_out/p3_region.patch` to `~/p3_region.patch`, then:
```bash
mkdir -p ~/p3_dev && cd ~/p3_dev && unzip -q ~/skeleton_v0_2.zip
cd ~/p3_dev/tpu_ablation && sed -i 's/\r$//' *.sh tests/*.sh
rmdir data && ln -s ~/tpu_ablation/data data
sha256sum tpu_nlp.py        # must be 7ba0feb24aa0f34c…  (unpatched v0.2)
patch -p2 < ~/p3_region.patch
sha256sum tpu_nlp.py        # must be 57613cf449967fd3…  (patched dev copy; proves the upload is intact)
bash identity_all.sh        # -> IDENTITY ALL OK
bash check_variant.sh a0_full
bash check_variant.sh a4_numeric
bash check_variant.sh a5_no_instnorm
bash check_variant.sh a6_no_padfix
```
Expected per variant (see `P3_PLAN.md` section 5): every log ends `CHECK OK`. `source_hash` = `57613cf4…`, and the
other three hashes equal the published v0.2 values.
- a0_full: 795,999 / 795,998
- a4_numeric: 796,007 / 795,978, with inactive `f_out.bias (1)` and `cat.weight (28)`
- a5_no_instnorm: 794,975 / 794,974
- a6_no_padfix: 795,999 / 795,998

Then send Person 1 the patch, the four `logs/check_*.log` files and the observed counts.

## Observed TC1 results
(none yet: fill in only from real logs)
