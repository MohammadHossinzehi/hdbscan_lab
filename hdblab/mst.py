"""Minimum spanning tree of the mutual reachability graph, and the
single linkage dendrogram built from it.

Prim's algorithm on the implicit complete graph is O(n^2) time but only
O(n) memory: each step computes one row of mutual reachability on the
fly. For a dense graph that is optimal; there is no edge list to sort.
"""

from __future__ import annotations

import numpy as np

from .distances import row_distances


def prim_mst(X: np.ndarray, core: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Return MST edges as an (n-1, 3) array of (u, v, weight)."""
    n = len(X)
    edges = np.empty((max(n - 1, 0), 3))
    if n <= 1:
        return edges
    in_tree = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    src = np.full(n, -1, dtype=np.int64)
    cur = 0
    in_tree[0] = True
    for step in range(n - 1):
        d = row_distances(X[cur], X, metric)
        mr = np.maximum(np.maximum(d, core), core[cur])
        upd = (~in_tree) & (mr < best)
        best[upd] = mr[upd]
        src[upd] = cur
        cand = np.where(in_tree, np.inf, best)
        nxt = int(np.argmin(cand))
        edges[step] = (src[nxt], nxt, best[nxt])
        in_tree[nxt] = True
        cur = nxt
    return edges


class UnionFind:
    """Union find over 2n-1 dendrogram node ids with path halving."""

    def __init__(self, n: int):
        self.parent = np.arange(2 * n - 1, dtype=np.int64)
        self.size = np.concatenate([np.ones(n, dtype=np.int64),
                                    np.zeros(n - 1, dtype=np.int64)])
        self.next_label = n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return int(x)

    def union(self, a: int, b: int) -> int:
        new = self.next_label
        self.parent[a] = new
        self.parent[b] = new
        self.size[new] = self.size[a] + self.size[b]
        self.next_label += 1
        return new


def single_linkage(mst: np.ndarray, n: int) -> np.ndarray:
    """SciPy style linkage matrix Z from MST edges.

    Row i of Z merges nodes Z[i,0] and Z[i,1] at height Z[i,2] into node
    n+i of size Z[i,3]. Leaves are 0..n-1.
    """
    order = np.argsort(mst[:, 2], kind="mergesort")
    uf = UnionFind(n)
    Z = np.empty((n - 1, 4))
    for i, e in enumerate(order):
        a, b, w = int(mst[e, 0]), int(mst[e, 1]), mst[e, 2]
        ra, rb = uf.find(a), uf.find(b)
        Z[i] = (ra, rb, w, uf.size[ra] + uf.size[rb])
        uf.union(ra, rb)
    return Z
