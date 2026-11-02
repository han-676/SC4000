#!/usr/bin/env python3
"""Re-evaluate completed TGraph fold checkpoints under inference overrides.

This executes the definitions from a collection's ``tpu_nlp.py`` without
dispatching one of its stages, then evaluates each saved fold checkpoint on its
original held-out graphs. Existing checkpoints and ``done_fold*.json`` files
are read-only; results are written to a separate JSON file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def load_training_namespace(source_path: Path, overrides: list[str]) -> dict[str, object]:
    source = source_path.read_text()
    lines = source.splitlines()
    if not lines or "[ARGS.stage]()" not in lines[-1]:
        raise RuntimeError(
            "unexpected tpu_nlp.py ending; refusing to execute because the stage "
            "dispatch line could not be identified"
        )
    definitions_only = "\n".join(lines[:-1]) + "\n"

    old_argv = sys.argv
    sys.argv = [str(source_path), "--stage", "predict"]
    if overrides:
        sys.argv.extend(["--set", *overrides])
    namespace: dict[str, object] = {
        "__file__": str(source_path),
        "__name__": "_tgraph_checkpoint_reevaluation_",
    }
    try:
        exec(compile(definitions_only, str(source_path), "exec"), namespace)
    finally:
        sys.argv = old_argv
    return namespace


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("collection_dir", type=Path)
    parser.add_argument("--eval-chunk", type=int, required=True)
    parser.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.collection_dir.expanduser().resolve()
    source_path = root / "tpu_nlp.py"
    if not source_path.is_file():
        parser.error(f"training source not found: {source_path}")
    if args.eval_chunk < 1:
        parser.error("--eval-chunk must be positive")

    ns = load_training_namespace(source_path, [f"EVAL_CHUNK={args.eval_chunk}"])
    torch = ns["torch"]
    collection = str(ns["COLLECTION"])
    out_dir = Path(ns["OUT"])
    results: list[dict[str, object]] = []

    for fold in args.folds:
        checkpoint = out_dir / f"model_fold{fold}.pt"
        done = out_dir / f"done_fold{fold}.json"
        if not checkpoint.is_file() or not done.is_file():
            raise FileNotFoundError(f"missing checkpoint or metadata for fold {fold}")

        all_files = ns["ALL_FILES"]
        fold_of = ns["FOLD_OF"]
        valid_files = [path for path, assigned in zip(all_files, fold_of) if int(assigned) == fold]
        started = time.time()
        print(f"fold {fold}: loading {len(valid_files)} held-out graphs", flush=True)
        valid = ns["load_graphs"](valid_files, f"reeval{fold}")
        model, norm = ns["load_model"](checkpoint)
        batches = [ns["GraphBatch"](graph, norm) for graph in valid]
        tau, per_graph = ns["evaluate"](
            model,
            valid,
            batches,
            norm,
            ns["FINAL_VAL_CONFIGS"],
            ns["FINAL_TTA"],
        )
        ci_low, ci_high = ns["ci95"](per_graph)
        result = {
            "fold": fold,
            "n_valid": len(valid),
            "best_epoch": json.loads(done.read_text())["best_epoch"],
            "val_tau": tau,
            "ci95": [ci_low, ci_high],
            "per_graph": per_graph,
            "elapsed_minutes": (time.time() - started) / 60,
        }
        results.append(result)
        print(
            f"fold {fold}: tau {tau:+.4f} [{ci_low:+.3f}, {ci_high:+.3f}] "
            f"in {result['elapsed_minutes']:.1f} min",
            flush=True,
        )
        del model, norm, batches, valid
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_graph_scores = [score for result in results for score in result["per_graph"].values()]
    summary = {
        "collection": collection,
        "experiment": "checkpoint_reevaluation",
        "eval_chunk": args.eval_chunk,
        "final_val_configs": ns["FINAL_VAL_CONFIGS"],
        "final_tta": ns["FINAL_TTA"],
        "folds": results,
        "graph_count": len(all_graph_scores),
        "graph_mean_tau": sum(all_graph_scores) / len(all_graph_scores),
    }
    output = args.output or out_dir / f"reeval_eval_chunk_{args.eval_chunk}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"overall graph mean tau: {summary['graph_mean_tau']:+.4f}")
    print(f"saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
