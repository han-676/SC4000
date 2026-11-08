"""Dependency-free checks for the A3-removal migration; no data, GPU or training.

Run: python3 tests/test_scope.py
"""
import ast
import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ["a0_full", "a0_seed1", "a0_seed2", "a1_no_cross", "a2_no_se",
            "a4_numeric", "a5_no_instnorm", "a6_no_padfix"]


def assignments(path, names):
    tree = ast.parse(path.read_text())
    return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in names}


source = (ROOT / "tpu_nlp.py").read_text()
start = source.index("ABLATIONS =")
end = source.index("# =============================== arguments", start)
scope = {"re": re, "HIDDEN": 256}
exec(source[start:end], scope)
assert scope["MANDATORY"] == EXPECTED
assert len(scope["VARIANTS"]) == 18
assert not any(n.startswith("a3_") for n in scope["VARIANTS"])
assert "USE_EDGES" not in source
assert scope["INACTIVE_ATOL"] == 1e-7 and scope["ACTIVE_MIN"] == 1e-10
analysis = assignments(ROOT / "ablation_table.py", {"ABLATIONS", "LABELS", "A0_SEEDS"})
assert analysis["ABLATIONS"] == scope["ABLATIONS"]
assert analysis["A0_SEEDS"] + list(analysis["ABLATIONS"]) == EXPECTED
assert set(analysis["LABELS"]) == set(EXPECTED)
for name, change in scope["VARIANTS"].items():
    if name in ("a0_full", "a0_seed1", "a0_seed2"):
        expected = {} if name == "a0_full" else {"TRAIN_SEED": int(name[-1])}
    else:
        base = re.sub(r"_seed\d+$", "", name)
        expected = dict(analysis["ABLATIONS"][base])
        if name != base:
            expected["TRAIN_SEED"] = int(name[-1])
    assert change == expected, name
runner = (ROOT / "identity_all.sh").read_text()
loops = re.findall(r"for a in (.*?); do", runner)
assert len(loops) == 2
assert all(line.split() == list(scope["ABLATIONS"]) for line in loops)
print("SCOPE OK: 8 mandatory runs, 18 presets; source, analysis and CPU runner agree")


class EdgesAlwaysEnabled(ast.NodeTransformer):
    def visit_If(self, node):
        if isinstance(node.test, ast.Name) and node.test.id == "USE_EDGES":
            return node.body
        return self.generic_visit(node)


def models(text):
    tree = EdgesAlwaysEnabled().visit(ast.parse(text))
    return {n.name: ast.dump(n, include_attributes=False) for n in tree.body
            if isinstance(n, ast.ClassDef)}


# The new model must be exactly the previous model with its edge switch fixed to True.
# This checks A0 and all retained variants structurally; numerical GPU equivalence is a separate gate.
archive = ROOT / "frozen_v1.zip"
assert hashlib.sha256(archive.read_bytes()).hexdigest() == (
    "f83457e08a23981a3f60385c29bc71111dc53ece4e050066064f18747972f08f"
), "Unexpected frozen-v1 reference archive"
with zipfile.ZipFile(archive) as z:
    reference = z.read("tpu_ablation/tpu_nlp.py").decode()
    assert models(source) == models(reference), "Unexpected model change beyond enabling edges"
    for name in ("evaluation_manifest.npz", "fold_manifest.csv", "env_lock.txt", "env_check.py"):
        assert (ROOT / name).read_bytes() == z.read("tpu_ablation/" + name), name
print("MODEL STRUCTURE OK: equivalent to frozen v1 with edges enabled; manifests/environment unchanged")
