"""Train every model on several random splits and print mean ± std for each metric.

    python tools/benchmark.py                 # seeds 42, 1, 2 (the numbers in the README)
    python tools/benchmark.py --seeds 42 7    # any seeds; extra arguments go to train.py

Writes a Markdown table to stdout, to artifacts/benchmark.md, and to the GitHub
Actions job summary when it runs in CI.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLUMNS = [  # (header, path into results.json, lower is better)
    ("RMSE ↓", ("rmse",)),
    ("MAE ↓", ("mae",)),
    ("Precision@{k} (test items)", ("test_items", "precision@{k}")),
    ("NDCG@{k} (test items)", ("test_items", "ndcg@{k}")),
    ("Precision@{k} (full catalogue)", ("full_catalog", "precision@{k}")),
    ("Recall@{k} (full catalogue)", ("full_catalog", "recall@{k}")),
    ("NDCG@{k} (full catalogue)", ("full_catalog", "ndcg@{k}")),
]


def get(res: dict, path: tuple, k: int):
    for key in path:
        res = res.get(key.format(k=k)) if isinstance(res, dict) else None
        if res is None:
            return None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    ap.add_argument("--k", type=int, default=10)
    args, extra = ap.parse_known_args()

    runs = []
    for seed in args.seeds:
        out = os.path.join(ROOT, "artifacts", f"seed{seed}")
        cmd = [sys.executable, os.path.join(ROOT, "train.py"), "--seed", str(seed),
               "--k", str(args.k), "--out", out, *extra]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT)
        with open(os.path.join(out, "results.json")) as f:
            runs.append(json.load(f))

    lines = [f"Mean ± std over {len(runs)} random splits (seeds {', '.join(map(str, args.seeds))}), "
             f"K = {args.k}, relevant = rated ≥ 4.", "",
             "| Model | " + " | ".join(h.format(k=args.k) for h, _ in COLUMNS) + " |",
             "|---" * (len(COLUMNS) + 1) + "|"]
    for m, model in enumerate(runs[0]):
        cells = []
        for _, path in COLUMNS:
            vals = [get(run[m], path, args.k) for run in runs]
            cells.append("n/a" if any(v is None for v in vals)
                         else f"{np.mean(vals):.3f} ± {np.std(vals):.3f}")
        lines.append(f"| {model['model']} | " + " | ".join(cells) + " |")
    table = "\n".join(lines) + "\n"

    print("\n" + table)
    with open(os.path.join(ROOT, "artifacts", "benchmark.md"), "w") as f:
        f.write(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("## Benchmark\n\n" + table)


if __name__ == "__main__":
    main()
