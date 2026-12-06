import io
import itertools
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

from hdblab import HDBSCAN, adjusted_rand_index, dbscan, same_partition
from hdblab.__main__ import main
from hdblab.datasets import moons, nested, varied_density


class TestDBSCANStar(unittest.TestCase):
    def test_cut_matches_classic_dbscan_core_points(self):
        """DBSCAN* from the MST must equal textbook DBSCAN on core points, for every eps."""
        for seed in range(4):
            X, _ = varied_density(n=250, seed=seed)
            for ms in (3, 7):
                m = HDBSCAN(min_cluster_size=5, min_samples=ms).fit(X)
                for eps in np.quantile(m.mst_[:, 2], [0.2, 0.5, 0.8, 0.95]):
                    classic, core = dbscan(X, eps, ms)
                    star = m.dbscan_labels(eps)
                    np.testing.assert_array_equal(star >= 0, core)
                    self.assertTrue(same_partition(classic[core], star[core]))

    def test_dbscan_border_points_join_a_neighbouring_cluster(self):
        X, _ = moons(200, seed=1)
        labels, core = dbscan(X, 0.12, 6)
        D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        for i in np.flatnonzero(~core & (labels >= 0)):
            near_core = core & (D[i] <= 0.12)
            self.assertIn(labels[i], set(labels[near_core].tolist()))


class TestOutputs(unittest.TestCase):
    def setUp(self):
        self.X, self.y = varied_density(seed=4)
        self.m = HDBSCAN(min_cluster_size=15).fit(self.X)

    def test_ranges(self):
        m = self.m
        self.assertEqual(m.labels_.shape, (len(self.X),))
        self.assertTrue(np.all((m.probabilities_ >= 0) & (m.probabilities_ <= 1)))
        self.assertTrue(np.all(m.probabilities_[m.labels_ < 0] == 0))
        self.assertTrue(np.all((m.outlier_scores_ >= 0) & (m.outlier_scores_ <= 1)))
        self.assertAlmostEqual(m.cluster_persistence_.sum(), 1.0)
        # Every cluster has at least one point at full membership strength.
        for k in range(m.n_clusters_):
            self.assertAlmostEqual(m.probabilities_[m.labels_ == k].max(), 1.0)

    def test_glosh_separates_background_noise(self):
        s = self.m.outlier_scores_
        self.assertGreater(np.median(s[self.y < 0]), np.median(s[self.y >= 0]) + 0.3)

    def test_recovers_varied_density(self):
        self.assertEqual(self.m.n_clusters_, 3)
        self.assertGreater(adjusted_rand_index(self.y, self.m.labels_), 0.85)

    def test_moons_and_nested(self):
        X, y = moons(400, seed=0)
        lab = HDBSCAN(min_cluster_size=10).fit_predict(X)
        self.assertGreater(adjusted_rand_index(y, lab), 0.9)
        X, y = nested(seed=0)
        lab = HDBSCAN(min_cluster_size=20).fit_predict(X)
        keep = lab >= 0
        self.assertGreater(adjusted_rand_index(y[keep], lab[keep]), 0.9)


class TestInvariances(unittest.TestCase):
    def test_permutation_translation_and_scale(self):
        X, _ = varied_density(n=300, seed=7)
        base = HDBSCAN(min_cluster_size=12).fit_predict(X)
        perm = np.random.default_rng(0).permutation(len(X))
        lab_p = HDBSCAN(min_cluster_size=12).fit_predict(X[perm])
        self.assertTrue(same_partition(base[perm], lab_p))
        lab_t = HDBSCAN(min_cluster_size=12).fit_predict(3.5 * X + np.array([100.0, -7.0]))
        self.assertTrue(same_partition(base, lab_t))


class TestEdgeCases(unittest.TestCase):
    def test_tiny_inputs(self):
        self.assertEqual(HDBSCAN(min_cluster_size=2).fit_predict([[1.0, 2.0]]).tolist(), [-1])
        lab = HDBSCAN(min_cluster_size=5).fit_predict(np.arange(4.0))
        self.assertTrue(np.all(lab == -1))

    def test_exact_duplicates(self):
        X = np.vstack([np.zeros((10, 2)), np.ones((10, 2)) * 5,
                       np.random.default_rng(0).normal(5, 0.1, (5, 2))])
        m = HDBSCAN(min_cluster_size=5, min_samples=3).fit(X)
        self.assertTrue(np.all(np.isfinite(m.condensed_tree_.lambda_val)))
        self.assertTrue(np.all(np.isfinite(list(m.cluster_stability_.values()))))
        self.assertEqual(len(set(m.labels_[:10].tolist())), 1)
        self.assertNotEqual(m.labels_[0], m.labels_[10])

    def test_single_cluster_mode(self):
        blob = np.random.default_rng(3).normal(0, 1, (200, 2))
        ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        far = 7 * np.c_[np.cos(ang), np.sin(ang)]
        X = np.vstack([blob, far])
        forced = HDBSCAN(min_cluster_size=10, allow_single_cluster=True).fit(X)
        self.assertEqual(forced.n_clusters_, 1)
        self.assertGreater((forced.labels_[:200] == 0).mean(), 0.9)
        self.assertTrue(np.all(forced.labels_[200:] == -1))

    def test_other_metrics_run(self):
        X, y = varied_density(n=240, seed=1)
        for metric in ("manhattan", "chebyshev"):
            lab = HDBSCAN(min_cluster_size=12, metric=metric).fit_predict(X)
            self.assertGreater(adjusted_rand_index(y, lab), 0.7)
        Xc = X + np.array([20.0, 20.0])  # keep away from the origin for cosine
        HDBSCAN(min_cluster_size=12, metric="cosine").fit(Xc)


class TestMetrics(unittest.TestCase):
    def test_ari_matches_pair_counting(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            a, b = rng.integers(-1, 4, 25), rng.integers(0, 3, 25)
            pairs = list(itertools.combinations(range(25), 2))
            same_a = np.array([a[i] == a[j] for i, j in pairs])
            same_b = np.array([b[i] == b[j] for i, j in pairs])
            n11 = np.sum(same_a & same_b)
            exp = same_a.sum() * same_b.sum() / len(pairs)
            mx = (same_a.sum() + same_b.sum()) / 2
            self.assertAlmostEqual(adjusted_rand_index(a, b), (n11 - exp) / (mx - exp))
        self.assertEqual(adjusted_rand_index([0, 0, 1], [5, 5, 2]), 1.0)


class TestCLI(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        self.assertEqual(code, 0)
        return out.getvalue(), err.getvalue()

    def test_demo_and_tree(self):
        out, _ = self.run_cli("demo", "--dataset", "moons", "--min-cluster-size", "10")
        self.assertIn("HDBSCAN found 2 clusters", out)
        out, _ = self.run_cli("tree", "--dataset", "nested", "--min-cluster-size", "20")
        self.assertIn("<== selected", out)

    def test_cluster_csv_roundtrip(self):
        X, _ = moons(120, seed=2)
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "in.csv"), os.path.join(d, "out.csv")
            np.savetxt(src, X, delimiter=",", header="x,y", comments="")
            _, err = self.run_cli("cluster", src, "--out", dst, "--min-cluster-size", "8")
            with open(dst) as fh:
                rows = fh.read().strip().splitlines()
            self.assertEqual(rows[0], "label,probability,outlier_score")
            self.assertEqual(len(rows), 121)
            self.assertIn("clusters", err)


if __name__ == "__main__":
    unittest.main()
