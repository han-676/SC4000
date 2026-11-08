#!/usr/bin/env python
"""Freeze check (handoff 7.3 step 3): is A0 unchanged between skeleton v0 and frozen v1?

On the same GPU, from each package folder:
    python tpu_nlp.py --stage a0dump --out ~/a0_v0.pt          (in the skeleton v0 folder)
    python tpu_nlp.py --stage a0dump --out ~/a0_v1.pt          (in the frozen v1 folder)
    python compare_a0.py ~/a0_v0.pt ~/a0_v1.pt                 -> A0 UNCHANGED or a list of failures
Bit-for-bit equality is not required (GPU sparse ops are not deterministic).
"""
import sys
import torch

SCORE_TOL = dict(rtol=1e-5, atol=1e-6)
STEP_TOL = dict(rtol=1e-4, atol=1e-6)

a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:3])
fails = []
print(f"v0: {sys.argv[1]} (source {a['source_hash'][:12]}, {a['variant']}) | v1: {sys.argv[2]} (source {b['source_hash'][:12]}, {b['variant']})")
for d, p in ((a, sys.argv[1]), (b, sys.argv[2])):
    if d["variant"] != "a0_full": fails.append(f"{p} was dumped with VARIANT {d['variant']}, not a0_full")
if a["graphs"] != b["graphs"]: fails.append(f"different graphs: {a['graphs']} vs {b['graphs']}")
if any((x != y).any() for x, y in zip(a["rows"], b["rows"])): fails.append("different config rows")
shapes = lambda sd: {k: tuple(v.shape) for k, v in sd.items()}
if shapes(a["init"]) != shapes(b["init"]): fails.append(f"state_dict keys/shapes differ: {set(shapes(a['init'])) ^ set(shapes(b['init']))}")
if a["param_count_total"] != b["param_count_total"]: fails.append(f"param_count_total {a['param_count_total']} vs {b['param_count_total']}")
if not fails:
    bad = [k for k in a["init"] if not torch.equal(a["init"][k], b["init"][k])]
    if bad: fails.append(f"initial weights differ (same TRAIN_SEED): {bad[:5]}")
    for g, x, y in zip(a["graphs"], a["scores"], b["scores"]):
        x, y = torch.as_tensor(x), torch.as_tensor(y); ok = torch.allclose(y, x, **SCORE_TOL)
        print(f"  scores {g}: max |diff| {float((x - y).abs().max()):.2e} -> {'OK' if ok else 'FAIL'}")
        if not ok: fails.append(f"scores differ on {g}")
    worst = max(((float((a['after_step'][k].float() - b['after_step'][k].float()).abs().max()), k) for k in a["after_step"]))
    bad = [k for k in a["after_step"] if not torch.allclose(b["after_step"][k].float(), a["after_step"][k].float(), **STEP_TOL)]
    print(f"  after one training step: max |diff| {worst[0]:.2e} ({worst[1]}) -> {'OK' if not bad else 'FAIL'}")
    if bad: fails.append(f"parameters after one step differ: {bad[:5]}")
print(f"tolerances: scores {SCORE_TOL} | one step {STEP_TOL}")
if fails:
    print("A0 CHANGED:\n  " + "\n  ".join(fails)); sys.exit(1)
print("A0 UNCHANGED")
