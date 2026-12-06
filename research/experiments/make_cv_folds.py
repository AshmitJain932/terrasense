"""Fixed, documented city folds for the cross-validation protocol (run_benchmarks.py --cv-dir).

The 14 OSCD training cities are shuffled with a fixed seed and split into 5 folds (3, 3, 3, 3, 2 cities). The file is
committed so every run uses the same folds; it is written before any cross-validated model exists.
Usage: python research/experiments/make_cv_folds.py [--k 5] [--seed 0] [--out research/cv_folds.json]
"""

import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data_cache/oscd/npz"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "research/cv_folds.json"))
    a = ap.parse_args()
    manifest = json.loads((pathlib.Path(a.data) / "manifest.json").read_text())
    cities = sorted(m["file"].removesuffix(".npz") for m in manifest if m["split"] == "train")
    order = np.random.default_rng(a.seed).permutation(len(cities))
    folds = [sorted(cities[i] for i in order[k :: a.k]) for k in range(a.k)]
    out = {"k": a.k, "seed": a.seed, "cities": cities, "folds": folds}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(folds))


if __name__ == "__main__":
    main()
