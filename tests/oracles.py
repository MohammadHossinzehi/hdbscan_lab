"""Slow, obviously correct reference implementations used only by tests.

They share no code with the library beyond the input data, so agreement
is real evidence rather than the same bug computed twice.
"""

from __future__ import annotations

import itertools

import numpy as np


def brute_core(X, k):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    return np.sort(D, axis=1)[:, k - 1]


def brute_mreach(X, k):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
    c = brute_core(X, k)
    M = np.maximum(D, np.maximum(c[:, None], c[None]))
    np.fill_diagonal(M, 0)
    return M


def kruskal_weight(M):
    n = len(M)
    edges = sorted((M[i, j], i, j) for i in range(n) for j in range(i + 1, n))
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    total, used = 0.0, 0
    for w, i, j in edges:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            total += w
            used += 1
    return total, used


def naive_agglomerative(M):
    """O(n^3) single linkage: repeatedly merge the closest pair of clusters.

    Returns the dendrogram as nested tuples (height, left, right) with
    leaves as frozensets of one point, plus the sorted merge heights.
    """
    clusters = {i: (frozenset([i]), ("leaf", i)) for i in range(len(M))}
    heights = []
    while len(clusters) > 1:
        best = None
        keys = list(clusters)
        for a, b in itertools.combinations(keys, 2):
            sa, sb = clusters[a][0], clusters[b][0]
            d = min(M[i, j] for i in sa for j in sb)
            if best is None or d < best[0]:
                best = (d, a, b)
        d, a, b = best
        sa, ta = clusters.pop(a)
        sb, tb = clusters.pop(b)
        heights.append(d)
        clusters[a] = (sa | sb, ("node", d, sa | sb, ta, tb))
    return next(iter(clusters.values()))[1], sorted(heights)


def condensed_by_sets(dendro, mcs):
    """Recursive, set based condensation.

    Returns a list of (parent_points, child, lambda) where child is either
    ('point', i) or ('cluster', frozenset_of_points). Clusters are named
    by their point sets so labelling differences cannot matter.
    """
    rows = []

    def pts(t):
        return frozenset([t[1]]) if t[0] == "leaf" else t[2]

    def visit(t, cluster_pts):
        if t[0] == "leaf":
            return
        _, d, _, left, right = t
        lam = 1.0 / d
        L, R = pts(left), pts(right)
        if len(L) >= mcs and len(R) >= mcs:
            for sub in (left, right):
                rows.append((cluster_pts, ("cluster", pts(sub)), lam))
                visit(sub, pts(sub))
        else:
            for sub, S in ((left, L), (right, R)):
                if len(S) >= mcs:
                    visit(sub, cluster_pts)
                else:
                    rows.extend((cluster_pts, ("point", i), lam) for i in S)

    visit(dendro, pts(dendro))
    return rows


def best_antichain(children, stab, root, allow_root=False):
    """Exhaustively find the antichain of clusters with maximum total stability."""
    nodes = [c for c in stab if allow_root or c != root]
    anc = {}

    def ancestors_of(c):
        out = set()
        for p, ks in children.items():
            if c in ks:
                out.add(p)
                out |= ancestors_of(p)
        return out

    for c in nodes:
        anc[c] = ancestors_of(c)
    best_val, best_set = -1.0, set()
    for r in range(1, len(nodes) + 1):
        for combo in itertools.combinations(nodes, r):
            s = set(combo)
            if any(anc[c] & s for c in s):
                continue
            v = sum(stab[c] for c in s)
            if v > best_val + 1e-12:
                best_val, best_set = v, s
    return best_val, best_set
