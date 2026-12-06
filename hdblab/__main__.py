"""Command line interface: python -m hdblab {demo,cluster,tree} ..."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .datasets import DATASETS
from .dbscan import dbscan
from .hdbscan import HDBSCAN
from .metrics import adjusted_rand_index
from .plot import ascii_scatter, tree_text


def _load_csv(path: str) -> np.ndarray:
    try:
        X = np.loadtxt(path, delimiter=",", ndmin=2)
    except ValueError:
        X = np.loadtxt(path, delimiter=",", ndmin=2, skiprows=1)
    return X


def _model(args) -> HDBSCAN:
    return HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                   metric=args.metric, cluster_selection_method=args.method,
                   cluster_selection_epsilon=args.epsilon,
                   allow_single_cluster=args.single)


def cmd_demo(args) -> int:
    X, y = DATASETS[args.dataset](seed=args.seed)
    model = _model(args).fit(X)
    lab = model.labels_
    print(f"dataset={args.dataset}  n={len(X)}  min_cluster_size={args.min_cluster_size}")
    print(ascii_scatter(X, lab))
    print(f"HDBSCAN found {model.n_clusters_} clusters, {np.sum(lab < 0)} noise points, "
          f"ARI vs truth = {adjusted_rand_index(y, lab):.3f}")
    print("\nDBSCAN needs one global radius. Sweeping it on the same data:")
    print(f"  {'eps':>6}  {'clusters':>8}  {'noise':>5}  {'ARI':>6}")
    ms = args.min_samples or args.min_cluster_size
    best = -1.0
    for eps in np.quantile(model.mst_[:, 2], [0.5, 0.7, 0.8, 0.9, 0.95, 0.98]):
        dl, _ = dbscan(X, eps, ms, args.metric)
        ari = adjusted_rand_index(y, dl)
        best = max(best, ari)
        print(f"  {eps:6.3f}  {dl.max() + 1:8d}  {np.sum(dl < 0):5d}  {ari:6.3f}")
    print(f"best DBSCAN ARI in sweep = {best:.3f}")
    top = np.argsort(model.outlier_scores_)[::-1][:5]
    print("\nmost outlying points (GLOSH):")
    for i in top:
        print(f"  #{i:<4d} ({X[i, 0]:7.2f}, {X[i, 1]:7.2f})  score={model.outlier_scores_[i]:.3f}"
              f"  label={lab[i]}")
    return 0


def cmd_cluster(args) -> int:
    X = _load_csv(args.csv)
    model = _model(args).fit(X)
    out = sys.stdout if args.out in (None, "-") else open(args.out, "w")
    try:
        out.write("label,probability,outlier_score\n")
        for l, p, s in zip(model.labels_, model.probabilities_, model.outlier_scores_):
            out.write(f"{l},{p:.6f},{s:.6f}\n")
    finally:
        if out is not sys.stdout:
            out.close()
    print(f"{model.n_clusters_} clusters, {np.sum(model.labels_ < 0)} noise points "
          f"out of {len(X)}", file=sys.stderr)
    return 0


def cmd_tree(args) -> int:
    X = _load_csv(args.csv) if args.csv else DATASETS[args.dataset](seed=args.seed)[0]
    model = _model(args).fit(X)
    print(tree_text(model))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hdblab", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--min-cluster-size", type=int, default=15)
        sp.add_argument("--min-samples", type=int, default=None)
        sp.add_argument("--metric", default="euclidean")
        sp.add_argument("--method", choices=["eom", "leaf"], default="eom")
        sp.add_argument("--epsilon", type=float, default=0.0)
        sp.add_argument("--single", action="store_true", help="allow a single cluster")

    d = sub.add_parser("demo", help="cluster a synthetic dataset and compare with DBSCAN")
    d.add_argument("--dataset", choices=sorted(DATASETS), default="varied")
    d.add_argument("--seed", type=int, default=0)
    common(d)
    d.set_defaults(func=cmd_demo)

    c = sub.add_parser("cluster", help="cluster a numeric CSV, write labels as CSV")
    c.add_argument("csv")
    c.add_argument("--out", default=None)
    common(c)
    c.set_defaults(func=cmd_cluster)

    t = sub.add_parser("tree", help="print the condensed cluster tree")
    t.add_argument("csv", nargs="?")
    t.add_argument("--dataset", choices=sorted(DATASETS), default="varied")
    t.add_argument("--seed", type=int, default=0)
    common(t)
    t.set_defaults(func=cmd_tree)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
