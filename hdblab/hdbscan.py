"""The HDBSCAN estimator: glue between the pipeline stages."""

from __future__ import annotations

import numpy as np

from .dbscan import dbscan_star_from_mst
from .distances import METRICS, as_points, core_distances
from .hierarchy import (apply_epsilon, condense_tree, glosh_scores, label_points,
                        select_eom, select_leaves, stabilities)
from .mst import prim_mst, single_linkage


class HDBSCAN:
    """Hierarchical density based clustering (Campello, Moulavi & Sander 2013).

    Parameters
    ----------
    min_cluster_size : smallest group of points that counts as a cluster.
    min_samples : neighbourhood size for core distances (smoothing). Defaults
        to min_cluster_size. Larger values make the method more conservative:
        more points are declared noise.
    metric : 'euclidean', 'manhattan', 'chebyshev' or 'cosine'.
    cluster_selection_method : 'eom' (excess of mass, the default) or 'leaf'.
    cluster_selection_epsilon : merge clusters that only separate at
        distances below this value.
    allow_single_cluster : let the root be selected, so a dataset with one
        real cluster is not forced to split.
    single_cluster_outlier_threshold : when the root is the selected cluster,
        points that fall straight out of it are noise if their GLOSH score
        exceeds this (0.8 means their density is under a fifth of the
        cluster's peak).

    Fitted attributes
    -----------------
    labels_, probabilities_, outlier_scores_, core_distances_, mst_,
    single_linkage_tree_, condensed_tree_, cluster_stability_,
    selected_clusters_, cluster_persistence_
    """

    def __init__(self, min_cluster_size: int = 5, min_samples: int | None = None,
                 metric: str = "euclidean", cluster_selection_method: str = "eom",
                 cluster_selection_epsilon: float = 0.0,
                 allow_single_cluster: bool = False,
                 single_cluster_outlier_threshold: float = 0.8):
        if min_cluster_size < 2:
            raise ValueError("min_cluster_size must be at least 2")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
        if cluster_selection_method not in ("eom", "leaf"):
            raise ValueError("cluster_selection_method must be 'eom' or 'leaf'")
        if cluster_selection_epsilon < 0:
            raise ValueError("cluster_selection_epsilon must be non negative")
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self.cluster_selection_method = cluster_selection_method
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.allow_single_cluster = allow_single_cluster
        self.single_cluster_outlier_threshold = single_cluster_outlier_threshold

    def fit(self, X) -> "HDBSCAN":
        X = as_points(X)
        n = len(X)
        if n == 0:
            raise ValueError("cannot cluster an empty dataset")
        ms = self.min_samples if self.min_samples is not None else self.min_cluster_size
        ms = min(ms, n)
        self.X_ = X
        self.core_distances_ = core_distances(X, ms, self.metric)
        self.mst_ = prim_mst(X, self.core_distances_, self.metric)
        if n == 1:
            self.single_linkage_tree_ = np.empty((0, 4))
        else:
            self.single_linkage_tree_ = single_linkage(self.mst_, n)
        tree = condense_tree(self.single_linkage_tree_, n, self.min_cluster_size)
        self.condensed_tree_ = tree
        self.cluster_stability_ = stabilities(tree)
        if self.cluster_selection_method == "eom":
            sel = select_eom(tree, self.allow_single_cluster)
        else:
            sel = select_leaves(tree, self.allow_single_cluster)
        sel = apply_epsilon(tree, sel, self.cluster_selection_epsilon,
                            self.allow_single_cluster)
        labels, probs, order = label_points(tree, sel,
                                            self.single_cluster_outlier_threshold)
        self.labels_ = labels
        self.probabilities_ = probs
        self.selected_clusters_ = order
        self.outlier_scores_ = glosh_scores(tree)
        total = sum(self.cluster_stability_[c] for c in order) or 1.0
        self.cluster_persistence_ = np.array(
            [self.cluster_stability_[c] / total for c in order])
        return self

    def fit_predict(self, X) -> np.ndarray:
        return self.fit(X).labels_

    @property
    def n_clusters_(self) -> int:
        return len(self.selected_clusters_)

    def dbscan_labels(self, eps: float, min_cluster_size: int = 1) -> np.ndarray:
        """DBSCAN* clustering at radius eps, reusing the fitted MST (no refit)."""
        return dbscan_star_from_mst(self.mst_, self.core_distances_, eps,
                                    min_cluster_size)
