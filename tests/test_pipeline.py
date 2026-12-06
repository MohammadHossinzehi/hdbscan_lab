import unittest

import numpy as np

from hdblab import (HDBSCAN, condense_tree, core_distances, mutual_reachability_matrix,
                    prim_mst, single_linkage, stabilities)
from hdblab.distances import pairwise
from hdblab.hierarchy import select_eom

from oracles import (best_antichain, brute_core, brute_mreach, condensed_by_sets,
                     kruskal_weight, naive_agglomerative)


def blobs(seed, n=40):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-5, 5, size=(3, 2))
    k = rng.integers(0, 3, size=n)
    return centers[k] + rng.normal(0, rng.uniform(0.3, 1.2), size=(n, 2))


class TestDistances(unittest.TestCase):
    def test_core_distances_match_sorting(self):
        for seed in range(5):
            X = blobs(seed, 50)
            for k in (1, 2, 5, 13):
                np.testing.assert_allclose(core_distances(X, k, chunk=7), brute_core(X, k))

    def test_mutual_reachability_matrix(self):
        X = blobs(1, 30)
        c = brute_core(X, 4)
        np.testing.assert_allclose(mutual_reachability_matrix(X, c), brute_mreach(X, 4))

    def test_metrics_agree_with_definitions(self):
        rng = np.random.default_rng(0)
        A, B = rng.normal(size=(6, 3)), rng.normal(size=(5, 3))
        for metric, f in [
            ("euclidean", lambda a, b: np.sqrt(((a - b) ** 2).sum())),
            ("manhattan", lambda a, b: np.abs(a - b).sum()),
            ("chebyshev", lambda a, b: np.abs(a - b).max()),
            ("cosine", lambda a, b: 1 - a @ b / np.linalg.norm(a) / np.linalg.norm(b)),
        ]:
            want = np.array([[f(a, b) for b in B] for a in A])
            np.testing.assert_allclose(pairwise(A, B, metric), want, atol=1e-12)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            core_distances(np.zeros((3, 2)), 4)
        with self.assertRaises(ValueError):
            HDBSCAN().fit(np.array([[0.0, np.nan]]))
        with self.assertRaises(ValueError):
            HDBSCAN(min_cluster_size=1)
        with self.assertRaises(ValueError):
            HDBSCAN(metric="hamming")


class TestMSTAndLinkage(unittest.TestCase):
    def test_prim_weight_equals_kruskal(self):
        for seed in range(8):
            X = blobs(seed, 35)
            k = 1 + seed % 6
            c = brute_core(X, k)
            mst = prim_mst(X, c)
            want, used = kruskal_weight(brute_mreach(X, k))
            self.assertEqual(used, len(X) - 1)
            self.assertAlmostEqual(mst[:, 2].sum(), want, places=9)
            # It must actually span: n-1 edges joining all vertices.
            self.assertEqual(len(np.unique(mst[:, :2])), len(X))

    def test_merge_heights_match_naive_agglomeration(self):
        for seed in range(4):
            X = blobs(seed, 18)
            c = brute_core(X, 3)
            Z = single_linkage(prim_mst(X, c), len(X))
            _, heights = naive_agglomerative(brute_mreach(X, 3))
            np.testing.assert_allclose(Z[:, 2], heights)
            self.assertEqual(Z[-1, 3], len(X))
            self.assertTrue(np.all(np.diff(Z[:, 2]) >= 0))


def canonical_from_tree(tree):
    """Rewrite a CondensedTree with clusters named by their point sets."""
    names = {c: frozenset(tree.points_of(c).tolist()) for c in tree.cluster_ids()}
    rows = set()
    for p, ch, lam in zip(tree.parent, tree.child, tree.lambda_val):
        child = ("cluster", names[ch]) if ch >= tree.n_points else ("point", int(ch))
        rows.add((names[p], child, round(float(lam), 9)))
    return rows


class TestCondensedTree(unittest.TestCase):
    def test_matches_set_based_oracle(self):
        for seed in range(6):
            X = blobs(seed, 22)
            for mcs in (2, 3, 5):
                # min_samples=1 keeps all pairwise levels distinct, so the
                # hierarchy is unique; with larger k mutual reachability has
                # genuine ties and several dendrograms are equally valid.
                c = brute_core(X, 1)
                Z = single_linkage(prim_mst(X, c), len(X))
                tree = condense_tree(Z, len(X), mcs)
                dendro, _ = naive_agglomerative(brute_mreach(X, 1))
                want = {(p, ch, round(lam, 9)) for p, ch, lam in condensed_by_sets(dendro, mcs)}
                self.assertEqual(canonical_from_tree(tree), want, f"seed={seed} mcs={mcs}")

    def test_structural_invariants(self):
        X = blobs(3, 80)
        m = HDBSCAN(min_cluster_size=6).fit(X)
        t = m.condensed_tree_
        point_rows = t.child < t.n_points
        # Every point leaves the hierarchy exactly once.
        self.assertEqual(sorted(t.child[point_rows].tolist()), list(range(len(X))))
        # Children are born no earlier than their parent and are big enough.
        births = t.birth_lambda()
        for p, ch, lam, sz in zip(t.parent, t.child, t.lambda_val, t.child_size):
            self.assertGreaterEqual(lam, births[p] - 1e-12)
            if ch >= t.n_points:
                self.assertGreaterEqual(sz, 6)
                self.assertEqual(sz, len(t.points_of(ch)))
        # Stability is non negative everywhere.
        self.assertTrue(all(v >= 0 for v in stabilities(t).values()))


class TestSelection(unittest.TestCase):
    def test_eom_is_optimal_antichain(self):
        checked = 0
        for seed in range(30):
            X = blobs(seed, 45)
            t = HDBSCAN(min_cluster_size=4).fit(X).condensed_tree_
            kids = t.cluster_children()
            if len(kids) > 12:
                continue
            stab = stabilities(t)
            sel = select_eom(t)
            got = sum(stab[c] for c in sel)
            want, _ = best_antichain(kids, stab, t.root)
            if len(kids) > 1:
                self.assertAlmostEqual(got, want, places=9)
                checked += 1
        self.assertGreater(checked, 10)

    def test_leaf_selection_picks_leaves(self):
        X = blobs(5, 120)
        m = HDBSCAN(min_cluster_size=5, cluster_selection_method="leaf").fit(X)
        kids = m.condensed_tree_.cluster_children()
        for c in m.selected_clusters_:
            self.assertEqual(kids[c], [])

    def test_epsilon_merges_fine_splits(self):
        from hdblab.datasets import nested
        X, _ = nested(seed=2)
        base = HDBSCAN(min_cluster_size=10, cluster_selection_method="leaf").fit(X)
        merged = HDBSCAN(min_cluster_size=10, cluster_selection_method="leaf",
                         cluster_selection_epsilon=1.5).fit(X)
        self.assertLess(merged.n_clusters_, base.n_clusters_)
        births = merged.condensed_tree_.birth_lambda()
        for c in merged.selected_clusters_:
            self.assertGreaterEqual(1 / births[c], 1.5)
        # Every coarse cluster is a union of fine ones (a refinement).
        for f in range(base.n_clusters_):
            owners = set(merged.labels_[base.labels_ == f].tolist()) - {-1}
            self.assertLessEqual(len(owners), 1)


if __name__ == "__main__":
    unittest.main()
