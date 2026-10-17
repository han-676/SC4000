"""Shared paths and loaders for the TpuGraphs (Fast or Slow?) data."""
import hashlib
import os
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SC4000_DATA", PROJECT_ROOT / "data"))
PROCESSED_DIR = DATA_DIR / "processed"

# The five scored collections. Final score = mean of the per-collection scores.
COLLECTIONS = [
    "tile:xla",
    "layout:xla:random",
    "layout:xla:default",
    "layout:nlp:random",
    "layout:nlp:default",
]
SPLITS = ["train", "valid", "test"]


def npz_root() -> Path:
    """Find the `npz/` directory inside DATA_DIR (the Kaggle zip nests it, e.g. npz_all/npz)."""
    if (DATA_DIR / "npz").is_dir():
        return DATA_DIR / "npz"
    for p in DATA_DIR.rglob("npz"):
        if p.is_dir() and (p / "tile").is_dir():
            return p
    raise FileNotFoundError(
        f"no npz/ directory under {DATA_DIR}; run scripts/download_data.py or set SC4000_DATA"
    )


def collection_dir(collection: str, split: str) -> Path:
    # "tile:xla" -> npz/tile/xla/train ; "layout:nlp:random" -> npz/layout/nlp/random/train
    return npz_root().joinpath(*collection.split(":"), split)


def list_graphs(collection: str, split: str) -> list[Path]:
    return sorted(collection_dir(collection, split).glob("*.npz"))


def submission_id(collection: str, path: Path) -> str:
    """ID format used in sample_submission.csv, e.g. 'layout:xla:default:<graph name>'."""
    return f"{collection}:{path.stem}"


def load_graph(path: Path, keys=None) -> dict:
    """Load a graph file. npz arrays are read lazily, so pass `keys` to skip big arrays
    (node_config_feat can be several GB for NLP layout graphs)."""
    with np.load(path) as f:
        return {k: f[k] for k in (keys or f.files)}


def graph_hash(g: dict) -> str:
    """Content hash of the graph itself (not its configs); equal hashes = identical graphs."""
    h = hashlib.sha1()
    for k in ("node_opcode", "edge_index", "node_feat"):
        h.update(np.ascontiguousarray(g[k]).tobytes())
    return h.hexdigest()[:16]


def target_runtime(g: dict) -> np.ndarray:
    """Runtime used for ranking. Tile runtimes are normalised per config, layout runtimes are raw."""
    rt = g["config_runtime"].astype(np.float64)
    if "config_runtime_normalizers" in g:
        rt = rt / g["config_runtime_normalizers"]
    return rt


def iter_rows(path: Path, key: str, chunk: int | None = None, chunk_bytes: int = 64 * 2**20):
    """Stream the first axis of a big npz array in chunks without loading it all
    (node_config_feat for NLP layout can exceed 1 GB once decompressed)."""
    with zipfile.ZipFile(path) as z, z.open(f"{key}.npy") as f:
        major, _ = np.lib.format.read_magic(f)
        read_header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read_header(f)
        assert not fortran
        row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        chunk = chunk or max(1, chunk_bytes // row_bytes)
        for start in range(0, shape[0], chunk):
            n = min(chunk, shape[0] - start)
            yield np.frombuffer(f.read(n * row_bytes), dtype=dtype).reshape((n, *shape[1:]))


def processed_path(collection: str, split: str, graph: str) -> Path:
    return PROCESSED_DIR.joinpath(*collection.split(":"), split, f"{graph}.npz")


def load_processed(collection: str, split: str):
    """Yield model-ready graphs written by preprocessing.py, plus the graph name."""
    for path in sorted(PROCESSED_DIR.joinpath(*collection.split(":"), split).glob("*.npz")):
        with np.load(path) as f:
            yield {"graph": path.stem, **{k: f[k] for k in f.files}}
