"""Classic DBSCAN and DBSCAN* (a horizontal cut through the HDBSCAN hierarchy).

DBSCAN* is DBSCAN without border points: only core points are clustered.
Its clusters at radius eps are exactly the connected components of the
mutual reachability MST after deleting edges heavier than eps, so once
HDBSCAN has been fitted, every eps is available for the cost of a
union find pass. The tests use classic DBSCAN as an independent oracle
for that claim.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .distances import as_points, row_distances


def dbscan(X, eps: float, min_samples: int = 5, metric: str = "euclidean"
           ) -> tuple[np.ndarray, np.ndarray]:
    """Textbook DBSCAN (Ester et al. 1996). Returns (labels, core_mask).

    min_samples counts the point itself, matching the HDBSCAN convention.
    Border points go to the first cluster that reaches them, as in the
    original paper, so border labels depend on visiting order; core
    point labels do not.
    """
    X = as_points(X)
    n = len(X)
    neigh = [np.flatnonzero(row_distances(X[i], X, metric) <= eps) for i in range(n)]
    core = np.array([len(nb) >= min_samples for nb in neigh])
    labels = np.full(n, -1, dtype=np.int64)
    cid = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = cid
        q = deque([i])
        while q:
            j = q.popleft()
            if not core[j]:
                continue
            for k in neigh[j]:
                if labels[k] == -1:
                    labels[k] = cid
                    q.append(k)
        cid += 1
    return labels, core


def dbscan_star_from_mst(mst: np.ndarray, core: np.ndarray, eps: float,
                         min_cluster_size: int = 1) -> np.ndarray:
    """Flat DBSCAN* clustering at radius eps from a mutual reachability MST."""
    n = len(core)
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v, w in mst:
        if w <= eps:
            a, b = find(int(u)), find(int(v))
            if a != b:
                parent[a] = b
    is_core = core <= eps
    roots = np.array([find(i) for i in range(n)])
    labels = np.full(n, -1, dtype=np.int64)
    next_id = 0
    mapping: dict[int, int] = {}
    for r in np.unique(roots[is_core]):
        members = is_core & (roots == r)
        if members.sum() >= min_cluster_size:
            mapping[int(r)] = next_id
            next_id += 1
    for i in np.flatnonzero(is_core):
        labels[i] = mapping.get(int(roots[i]), -1)
    return labels
