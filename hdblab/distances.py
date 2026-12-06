"""Distance primitives: pairwise metrics, core distances, mutual reachability.

Everything here is computed in row chunks so memory stays O(chunk * n)
instead of O(n^2); nothing ever materialises the full distance matrix
unless a caller explicitly asks for it (the test oracles do).
"""

from __future__ import annotations

import numpy as np

METRICS = ("euclidean", "manhattan", "chebyshev", "cosine")


def as_points(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError("expected a 2D array of shape (n_samples, n_features)")
    if not np.all(np.isfinite(X)):
        raise ValueError("input contains NaN or infinite values")
    return X


def pairwise(A: np.ndarray, B: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Distances between every row of A and every row of B, shape (len(A), len(B))."""
    A = np.atleast_2d(A)
    B = np.atleast_2d(B)
    if metric == "euclidean":
        # Expanded form is fast but can go slightly negative through
        # cancellation, so clamp before the square root.
        sq = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
        np.maximum(sq, 0.0, out=sq)
        return np.sqrt(sq)
    if metric == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(-1)
    if metric == "chebyshev":
        return np.abs(A[:, None, :] - B[None, :, :]).max(-1)
    if metric == "cosine":
        na = np.linalg.norm(A, axis=1)
        nb = np.linalg.norm(B, axis=1)
        if np.any(na == 0) or np.any(nb == 0):
            raise ValueError("cosine distance is undefined for zero vectors")
        sim = (A @ B.T) / na[:, None] / nb[None, :]
        return np.clip(1.0 - sim, 0.0, 2.0)
    raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")


def exact_euclidean_row(x: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Direct difference Euclidean distances (no cancellation error)."""
    return np.sqrt(((X - x) ** 2).sum(1))


def row_distances(x: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray:
    if metric == "euclidean":
        return exact_euclidean_row(x, X)
    return pairwise(x[None, :], X, metric)[0]


def core_distances(X: np.ndarray, min_samples: int, metric: str = "euclidean",
                   chunk: int = 256) -> np.ndarray:
    """Distance from each point to its min_samples th nearest neighbour.

    The point itself counts as its own first neighbour (distance 0), the
    convention used by Campello et al. and by the reference hdbscan
    library. So min_samples=1 gives core distance 0 everywhere and the
    algorithm degenerates to plain single linkage.
    """
    n = len(X)
    if not 1 <= min_samples <= n:
        raise ValueError(f"min_samples must be in [1, {n}], got {min_samples}")
    out = np.empty(n)
    k = min_samples - 1
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        if metric == "euclidean":
            D = np.sqrt(((X[start:stop, None, :] - X[None, :, :]) ** 2).sum(-1))
        else:
            D = pairwise(X[start:stop], X, metric)
        D[np.arange(stop - start), np.arange(start, stop)] = 0.0
        out[start:stop] = np.partition(D, k, axis=1)[:, k]
    return out


def mutual_reachability_matrix(X: np.ndarray, core: np.ndarray,
                               metric: str = "euclidean") -> np.ndarray:
    """Dense mutual reachability matrix. O(n^2) memory: tests and small data only."""
    n = len(X)
    D = np.stack([row_distances(X[i], X, metric) for i in range(n)])
    M = np.maximum(D, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(M, 0.0)
    return M
