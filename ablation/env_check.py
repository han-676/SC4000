#!/usr/bin/env python
"""Preflight: does the active Python environment equal env_lock.txt?  python env_check.py  -> ENV OK (exit 0) or ENV MISMATCH (exit 1)

Compares the Python version, torch's CUDA build and every package pinned in env_lock.txt (exact versions).
"""
import re, sys
from importlib import metadata
from pathlib import Path

EXPECTED_PYTHON = "3.11.14"
EXPECTED_TORCH_CUDA = "12.6"

lock = Path(__file__).resolve().parent / "env_lock.txt"
want = dict(l.strip().split("==", 1) for l in lock.read_text().splitlines() if l.strip() and not l.startswith("#"))
norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
have = {norm(d.metadata["Name"]): d.version for d in metadata.distributions()}
bad = []
py = ".".join(map(str, sys.version_info[:3]))
if py != EXPECTED_PYTHON: bad.append(f"python {py} (expected {EXPECTED_PYTHON})")
for n, v in sorted(want.items()):
    got = have.get(norm(n))
    if got != v: bad.append(f"{n} {got or 'MISSING'} (expected {v})")
try:
    import torch
    if torch.version.cuda != EXPECTED_TORCH_CUDA: bad.append(f"torch CUDA {torch.version.cuda} (expected {EXPECTED_TORCH_CUDA})")
    cuda = torch.version.cuda
except Exception as e:
    bad.append(f"torch import failed: {e}"); cuda = None
print(f"python {py} | torch {have.get('torch')} (CUDA {cuda}) | numpy {have.get('numpy')} | pandas {have.get('pandas')} | "
      f"scipy {have.get('scipy')} | {len(want)} pinned packages checked against {lock.name}")
if bad:
    print("ENV MISMATCH:\n  " + "\n  ".join(bad)); sys.exit(1)
print("ENV OK")
