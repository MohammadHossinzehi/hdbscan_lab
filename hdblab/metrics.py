"""Clustering comparison metrics, implemented from the contingency table."""

from __future__ import annotations

import numpy as np


def contingency(a, b) -> np.ndarray:
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("label arrays must have the same length")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    C = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(C, (ai, bi), 1)
    return C


def _comb2(x):
    x = np.asarray(x, dtype=float)
    return x * (x - 1) / 2.0


def adjusted_rand_index(a, b) -> float:
    """Hubert & Arabie ARI. 1 is identical, about 0 is chance. Noise (-1) is a label."""
    C = contingency(a, b)
    n = C.sum()
    if n < 2:
        return 1.0
    sum_ij = _comb2(C).sum()
    sum_a = _comb2(C.sum(1)).sum()
    sum_b = _comb2(C.sum(0)).sum()
    expected = sum_a * sum_b / _comb2(n)
    max_index = (sum_a + sum_b) / 2.0
    if max_index == expected:
        return 1.0
    return float((sum_ij - expected) / (max_index - expected))


def same_partition(a, b) -> bool:
    """True if two labelings are equal up to renaming of labels."""
    C = contingency(a, b)
    return bool(((C > 0).sum(0) == 1).all() and ((C > 0).sum(1) == 1).all())
