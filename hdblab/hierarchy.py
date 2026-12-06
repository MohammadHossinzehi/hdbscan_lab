"""Condensed cluster tree, stability, flat cluster extraction, GLOSH.

Lambda is density: lambda = 1 / distance. A cluster is born at the lambda
where it splits away from its parent and loses points as lambda grows
(the distance threshold shrinks). The condensed tree records only
"real" splits, where both sides have at least min_cluster_size points;
everything smaller is treated as points falling out of the cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CondensedTree:
    parent: np.ndarray      # cluster id (>= n_points)
    child: np.ndarray       # point id (< n_points) or cluster id
    lambda_val: np.ndarray  # density at which child leaves parent
    child_size: np.ndarray  # 1 for points, cluster size for clusters
    n_points: int
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def root(self) -> int:
        return self.n_points

    def cluster_ids(self) -> np.ndarray:
        if len(self.parent) == 0:
            return np.array([self.root])
        return np.arange(self.root, int(self.parent.max()) + 1)

    def cluster_rows(self) -> np.ndarray:
        return self.child >= self.n_points

    def cluster_parent(self) -> dict[int, int]:
        m = self.cluster_rows()
        return dict(zip(self.child[m].tolist(), self.parent[m].tolist()))

    def cluster_children(self) -> dict[int, list[int]]:
        kids: dict[int, list[int]] = {int(c): [] for c in self.cluster_ids()}
        m = self.cluster_rows()
        for p, c in zip(self.parent[m].tolist(), self.child[m].tolist()):
            kids[p].append(c)
        return kids

    def birth_lambda(self) -> dict[int, float]:
        births = {int(c): 0.0 for c in self.cluster_ids()}
        m = self.cluster_rows()
        for c, lam in zip(self.child[m].tolist(), self.lambda_val[m].tolist()):
            births[c] = lam
        return births

    def point_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """For each point, (immediate parent cluster, lambda it falls out at)."""
        m = ~self.cluster_rows()
        par = np.full(self.n_points, self.root, dtype=np.int64)
        lam = np.zeros(self.n_points)
        par[self.child[m]] = self.parent[m]
        lam[self.child[m]] = self.lambda_val[m]
        return par, lam

    def max_lambda(self) -> dict[int, float]:
        """Largest lambda at which any point in each cluster's subtree leaves."""
        deaths = {int(c): 0.0 for c in self.cluster_ids()}
        par, lam = self.point_rows()
        for p, l in zip(par.tolist(), lam.tolist()):
            if l > deaths[p]:
                deaths[p] = l
        cp = self.cluster_parent()
        for c in sorted(cp, reverse=True):  # children have larger ids
            deaths[cp[c]] = max(deaths[cp[c]], deaths[c])
        return deaths

    def points_of(self, cluster: int) -> np.ndarray:
        """All points in a cluster's subtree."""
        kids = self.cluster_children()
        par, _ = self.point_rows()
        stack, members = [cluster], set()
        while stack:
            c = stack.pop()
            members.add(c)
            stack.extend(kids[c])
        return np.flatnonzero(np.isin(par, list(members)))


def condense_tree(Z: np.ndarray, n: int, min_cluster_size: int) -> CondensedTree:
    """Collapse the single linkage dendrogram into a condensed tree."""
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2")
    if n == 1:
        return CondensedTree(np.array([n]), np.array([0]), np.array([0.0]),
                             np.array([1]), n)

    def size(node: int) -> int:
        return 1 if node < n else int(Z[node - n, 3])

    def leaves(node: int) -> list[int]:
        out, stack = [], [node]
        while stack:
            x = stack.pop()
            if x < n:
                out.append(x)
            else:
                stack.append(int(Z[x - n, 0]))
                stack.append(int(Z[x - n, 1]))
        return out

    root = 2 * n - 2
    relabel = {root: n}
    next_label = n + 1
    rows: list[tuple[int, int, float, int]] = []
    queue = [root]
    head = 0
    while head < len(queue):  # breadth first, so child ids exceed parent ids
        node = queue[head]
        head += 1
        left, right, dist = int(Z[node - n, 0]), int(Z[node - n, 1]), Z[node - n, 2]
        lam = 1.0 / dist if dist > 0 else np.inf
        me = relabel[node]
        ls, rs = size(left), size(right)
        big_l, big_r = ls >= min_cluster_size, rs >= min_cluster_size
        if big_l and big_r:
            for ch, sz in ((left, ls), (right, rs)):
                relabel[ch] = next_label
                rows.append((me, next_label, lam, sz))
                next_label += 1
                queue.append(ch)
        else:
            for ch, big in ((left, big_l), (right, big_r)):
                if big:
                    relabel[ch] = me  # same cluster, just shrinking
                    queue.append(ch)
                else:
                    rows.extend((me, p, lam, 1) for p in leaves(ch))

    arr = np.array(rows, dtype=float)
    lam = arr[:, 2]
    finite = np.isfinite(lam)
    if not finite.all():
        # Exact duplicates give zero distance, i.e. infinite density. Clamp
        # them to the densest finite level so stabilities stay finite.
        cap = lam[finite].max() if finite.any() else 1.0
        lam[~finite] = cap
    return CondensedTree(arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64),
                         lam, arr[:, 3].astype(np.int64), n)


def stabilities(tree: CondensedTree) -> dict[int, float]:
    """Excess of mass: sum over leaving points of (lambda_out - lambda_birth)."""
    births = tree.birth_lambda()
    stab = {int(c): 0.0 for c in tree.cluster_ids()}
    for p, lam, sz in zip(tree.parent.tolist(), tree.lambda_val.tolist(),
                          tree.child_size.tolist()):
        stab[p] += (lam - births[p]) * sz
    return stab


def _descendants(kids: dict[int, list[int]], c: int) -> list[int]:
    out, stack = [], list(kids[c])
    while stack:
        x = stack.pop()
        out.append(x)
        stack.extend(kids[x])
    return out


def select_eom(tree: CondensedTree, allow_single_cluster: bool = False) -> set[int]:
    """Excess of mass selection: maximise total stability over antichains."""
    stab = stabilities(tree)
    kids = tree.cluster_children()
    root = tree.root
    candidates = sorted(c for c in stab if allow_single_cluster or c != root)
    selected = {c: True for c in candidates}
    best = dict(stab)
    for c in reversed(candidates):  # leaves first
        sub = sum(best[k] for k in kids[c])
        if kids[c] and sub > best[c]:
            selected[c] = False
            best[c] = sub
        else:
            for d in _descendants(kids, c):
                selected[d] = False
    return {c for c, s in selected.items() if s}


def select_leaves(tree: CondensedTree, allow_single_cluster: bool = False) -> set[int]:
    kids = tree.cluster_children()
    leaves = {c for c, k in kids.items() if not k and c != tree.root}
    if not leaves and allow_single_cluster:
        return {tree.root}
    return leaves


def apply_epsilon(tree: CondensedTree, selected: set[int], epsilon: float,
                  allow_single_cluster: bool = False) -> set[int]:
    """Merge selected clusters born below distance epsilon (Malzer & Baum 2020).

    A cluster that only separates from its parent at a distance smaller
    than epsilon is replaced by the closest ancestor that was already a
    separate cluster at epsilon. This gives DBSCAN like behaviour at
    coarse scales while keeping HDBSCAN's adaptivity at fine ones.
    """
    if epsilon <= 0:
        return selected
    births = tree.birth_lambda()
    cparent = tree.cluster_parent()
    kids = tree.cluster_children()
    root = tree.root

    def eps_of(c: int) -> float:
        return np.inf if births[c] == 0 else 1.0 / births[c]

    out: set[int] = set()
    processed: set[int] = set()
    for c in sorted(selected):
        if c in processed:
            continue
        node = c
        if eps_of(node) < epsilon:
            while True:
                par = cparent.get(node, root)
                if par == root:
                    if allow_single_cluster:
                        node = root
                    break
                node = par
                if eps_of(node) > epsilon:
                    break
        out.add(node)
        processed.update(_descendants(kids, node))
        processed.add(node)
    # Drop anything that ended up nested under another selection.
    final = set(out)
    for c in out:
        final.difference_update(_descendants(kids, c))
    return final


def glosh_scores(tree: CondensedTree) -> np.ndarray:
    """GLOSH outlier score per point: 1 - lambda_point / lambda_max(parent)."""
    par, lam = tree.point_rows()
    deaths = tree.max_lambda()
    lmax = np.array([deaths[int(p)] for p in par])
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(lmax > 0, (lmax - lam) / lmax, 0.0)
    return np.clip(s, 0.0, 1.0)


def label_points(tree: CondensedTree, selected: set[int],
                 single_cluster_outlier_threshold: float = 0.8
                 ) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return (labels, membership probabilities, selected cluster ids in label order)."""
    n = tree.n_points
    order = sorted(selected)
    label_of = {c: i for i, c in enumerate(order)}
    cparent = tree.cluster_parent()
    par, lam = tree.point_rows()
    deaths = tree.max_lambda()
    glosh = glosh_scores(tree)
    labels = np.full(n, -1, dtype=np.int64)
    probs = np.zeros(n)
    owner_cache: dict[int, int] = {}

    def owner(c: int) -> int:
        if c in owner_cache:
            return owner_cache[c]
        path, node, found = [], c, -1
        while True:
            if node in selected:
                found = node
                break
            if node in owner_cache:
                found = owner_cache[node]
                break
            path.append(node)
            if node == tree.root:
                break
            node = cparent.get(node, tree.root)
        for p in path:
            owner_cache[p] = found
        owner_cache[c] = found
        return found

    for i in range(n):
        p = int(par[i])
        o = owner(p)
        if o < 0:
            continue
        if o == tree.root and p == tree.root and glosh[i] > single_cluster_outlier_threshold:
            continue  # single cluster mode: points that left the root early are noise
        labels[i] = label_of[o]
        d = deaths[o]
        probs[i] = 1.0 if d <= 0 else min(lam[i], d) / d
    return labels, probs, order
