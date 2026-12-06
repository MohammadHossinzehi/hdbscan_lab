"""Small synthetic datasets that are hard for centroid and fixed eps methods."""

from __future__ import annotations

import numpy as np


def varied_density(n: int = 600, noise: float = 0.1, seed: int = 0):
    """Three blobs at very different densities plus uniform background noise.

    No single DBSCAN eps separates all three: a radius small enough for
    the tight blob shatters the diffuse one. Labels: -1 for noise.
    """
    rng = np.random.default_rng(seed)
    n_noise = int(n * noise)
    n_clu = n - n_noise
    sizes = [n_clu // 3, n_clu // 3, n_clu - 2 * (n_clu // 3)]
    centers = np.array([[-6.0, 4.0], [0.0, -4.0], [6.0, 4.0]])
    spreads = [0.25, 0.8, 1.6]
    pts, lab = [], []
    for k, (m, c, s) in enumerate(zip(sizes, centers, spreads)):
        pts.append(rng.normal(c, s, size=(m, 2)))
        lab.append(np.full(m, k))
    pts.append(rng.uniform([-12, -10], [12, 10], size=(n_noise, 2)))
    lab.append(np.full(n_noise, -1))
    return np.vstack(pts), np.concatenate(lab)


def moons(n: int = 400, noise: float = 0.08, seed: int = 0):
    """Two interleaving half circles: non convex, so k means cannot split them."""
    rng = np.random.default_rng(seed)
    a = n // 2
    b = n - a
    t1 = np.linspace(0, np.pi, a)
    t2 = np.linspace(0, np.pi, b)
    upper = np.c_[np.cos(t1), np.sin(t1)]
    lower = np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]
    X = np.vstack([upper, lower]) + rng.normal(0, noise, size=(n, 2))
    return X, np.r_[np.zeros(a, int), np.ones(b, int)]


def nested(n: int = 500, seed: int = 0):
    """A ring around a dense core, plus a separate small blob."""
    rng = np.random.default_rng(seed)
    m_ring, m_core = int(n * 0.5), int(n * 0.3)
    m_blob = n - m_ring - m_core
    th = rng.uniform(0, 2 * np.pi, m_ring)
    ring = np.c_[4 * np.cos(th), 4 * np.sin(th)] + rng.normal(0, 0.2, (m_ring, 2))
    core = rng.normal(0, 0.5, (m_core, 2))
    blob = rng.normal([9, 0], 0.4, (m_blob, 2))
    X = np.vstack([ring, core, blob])
    y = np.r_[np.zeros(m_ring, int), np.ones(m_core, int), np.full(m_blob, 2)]
    return X, y


DATASETS = {"varied": varied_density, "moons": moons, "nested": nested}
