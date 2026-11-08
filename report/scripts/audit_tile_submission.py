"""Audit saved tile checkpoint metadata and CSV provenance without executing tensor code.

Requires NumPy for decoding scalar metadata. Does not load models or run inference.
"""
import codecs
import collections
import csv
import hashlib
import io
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "report/analysis/tile"


class FloatStorage:
    pass


def tensor_metadata(storage, offset, size, stride, *args):
    return {"shape": size, "stride": stride}


class MetadataReader(pickle.Unpickler):
    """Allow only the known serialization helpers; torch tensors become shape records."""
    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("_codecs", "encode"): codecs.encode,
            ("numpy", "dtype"): np.dtype,
            ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar,
            ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
            ("torch", "FloatStorage"): FloatStorage,
            ("torch._utils", "_rebuild_tensor_v2"): tensor_metadata,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Unexpected pickle global: {module}.{name}")
        return allowed[module, name]

    def persistent_load(self, pid):
        return None  # Storage data is not needed for metadata.


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as f:
        records = list(csv.DictReader(f))
    assert len({r["ID"] for r in records}) == len(records)
    return records


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    for p in sorted((ROOT / "out/tile").glob("model_seed*.pt")):
        with zipfile.ZipFile(p) as z:
            key = next(n for n in z.namelist() if n.endswith("/data.pkl"))
            ck = MetadataReader(io.BytesIO(z.read(key))).load()
        expected = {"epochs": "100", "batch_kernels": "32", "configs": "64",
                    "loss": "listmle", "lr": "0.001", "weight_decay": "1e-05",
                    "warmup": "0.05", "clip": "1.0", "eval_every": "2", "select": "top5"}
        assert all(ck["args"][key] == value for key, value in expected.items())
        params = sum(int(np.prod(t["shape"])) for t in ck["model"].values())
        assert params == 518401
        checkpoints.append({"file": str(p.relative_to(ROOT)), "sha256": sha(p),
                            "parameter_count": params,
                            "hparams": ck["hparams"], "args": ck["args"],
                            "epoch": ck["epoch"], "valid": ck["valid"]})
    assert len(checkpoints) == 3
    assert sorted(int(c["args"]["seed"]) for c in checkpoints) == [0, 1, 2]
    (OUTPUT / "checkpoint_metadata.json").write_text(json.dumps(checkpoints, indent=2) + "\n")

    predictions = rows(ROOT / "out/tile/tile_predictions.csv")
    tile = {r["ID"]: r["TopConfigs"] for r in predictions}
    assert len(tile) == 844
    files = [ROOT / p for p in ("out/submission.csv", "out/tile/submission_with_tile.csv",
                               "out/layout/submission_all_layout.csv", "out/layout/submission_all_layout-2.csv")]
    audit = []
    for p in files:
        records = rows(p)
        tr = [r for r in records if r["ID"].startswith("tile:")]
        audit.append({"file": str(p.relative_to(ROOT)), "sha256": sha(p), "rows": len(records),
                      "tile_rows": len(tr),
                      "tile_placeholders": sum(r["TopConfigs"] == "0;1;2;3;4" for r in tr),
                      "tile_matches_saved": sum(tile.get(r["ID"]) == r["TopConfigs"] for r in tr)})
    # Reviewable candidate only: preserve every layout row of out/submission.csv,
    # replace only tile rows, and preserve the originals. This is not an uploaded artifact.
    base = rows(ROOT / "out/submission.csv")
    assert {r["ID"] for r in base if r["ID"].startswith("tile:")} == set(tile)
    candidate = OUTPUT / "submission_candidate_with_saved_tile.csv"
    with candidate.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "TopConfigs"])
        writer.writeheader()
        for r in base:
            writer.writerow({"ID": r["ID"], "TopConfigs": tile.get(r["ID"], r["TopConfigs"])})
    saved = rows(candidate)
    assert len(saved) == 894
    assert all(r["TopConfigs"] == tile[r["ID"]] for r in saved if r["ID"] in tile)
    assert [r for r in saved if r["ID"] not in tile] == [r for r in base if r["ID"] not in tile]
    submitted = ROOT / "out/submission_final.csv"
    assert submitted.is_file(), "Archive the user-identified final CSV as out/submission_final.csv first."
    assert submitted.read_bytes() == candidate.read_bytes(), "Final CSV differs from the reconstruction."
    (OUTPUT / "submission_provenance.json").write_text(json.dumps({
        "files": audit, "candidate": str(candidate.relative_to(ROOT)), "candidate_sha256": sha(candidate),
        "candidate_status": "Byte-identical reconstruction of user-identified final submission.",
        "kaggle_upload_identity": {
            "file": str(submitted.relative_to(ROOT)), "sha256": sha(submitted),
            "source": "User identified /Users/ngvanthang/Downloads/submission_final.csv as the final result.",
            "reported_public_score": 0.69644, "reported_private_score": 0.71890,
            "verification": "CSV content verified locally; upload/score association supplied by user, not Kaggle API.",
        },
    }, indent=2) + "\n")
    print("Audited three saved checkpoints and four submission files; preserved originals.")
    print("Reconstruction matches the user-identified final submission byte for byte.")


if __name__ == "__main__":
    main()
