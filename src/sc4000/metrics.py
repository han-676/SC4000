"""Competition metric, so local validation matches the leaderboard.

- tile:xla      -> top-5 slowdown score: 2 - best runtime among the 5 predicted configs / true best runtime
                   (1.0 = the true best config is in the top 5).
- layout:*      -> Kendall's tau between the predicted ranking and the true runtimes.
- overall       -> mean of the 5 per-collection scores (each one is a mean over graphs).

The formulas still need to be checked against the competition's Evaluation tab
before they are treated as final.
"""
import numpy as np
from scipy.stats import kendalltau


def tile_score(runtime: np.ndarray, pred_order: np.ndarray, k: int = 5) -> float:
    """runtime: true runtime per config. pred_order: config indices, predicted fastest first."""
    best_pred = runtime[np.asarray(pred_order[:k])].min()
    return float(2.0 - best_pred / runtime.min())


def layout_score(runtime: np.ndarray, pred_order: np.ndarray) -> float:
    """Kendall's tau between true runtime and predicted rank (rank 0 = predicted fastest)."""
    pred_rank = np.empty(len(pred_order), dtype=np.int64)
    pred_rank[np.asarray(pred_order)] = np.arange(len(pred_order))
    tau, _ = kendalltau(pred_rank, runtime)
    return float(tau)


def collection_score(collection: str, runtimes: list, pred_orders: list) -> float:
    fn = tile_score if collection.startswith("tile") else layout_score
    return float(np.mean([fn(r, p) for r, p in zip(runtimes, pred_orders)]))


def order_from_scores(pred_runtime: np.ndarray) -> np.ndarray:
    """Turn predicted runtimes (lower = faster) into an order, fastest first."""
    return np.argsort(pred_runtime, kind="stable")
