"""Terminal rendering: scatter plots and the condensed tree as text."""

from __future__ import annotations

import numpy as np

SYMBOLS = "ox+*#@%&=$ABCDEFGHJKLMNPQRSTUVWXYZ"


def ascii_scatter(X: np.ndarray, labels: np.ndarray, width: int = 72,
                  height: int = 24) -> str:
    """Plot 2D points; noise is '.', clusters get distinct symbols."""
    X = np.asarray(X, dtype=float)[:, :2]
    lo, hi = X.min(0), X.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    cols = ((X[:, 0] - lo[0]) / span[0] * (width - 1)).round().astype(int)
    rows = ((hi[1] - X[:, 1]) / span[1] * (height - 1)).round().astype(int)
    grid = [[" "] * width for _ in range(height)]
    # Draw noise first so clustered points win shared cells.
    order = np.argsort(labels >= 0, kind="stable")
    for i in order:
        lab = labels[i]
        ch = "." if lab < 0 else SYMBOLS[lab % len(SYMBOLS)]
        grid[rows[i]][cols[i]] = ch
    border = "+" + "-" * width + "+"
    body = "\n".join("|" + "".join(r) + "|" for r in grid)
    return f"{border}\n{body}\n{border}"


def tree_text(model) -> str:
    """Indented condensed tree with sizes, birth distance and stability."""
    tree = model.condensed_tree_
    kids = tree.cluster_children()
    births = tree.birth_lambda()
    stab = model.cluster_stability_
    selected = set(model.selected_clusters_)
    sizes = {c: len(tree.points_of(c)) for c in kids}
    lines = []

    def walk(c: int, depth: int) -> None:
        b = births[c]
        born = "inf" if b == 0 else f"{1 / b:.4g}"
        mark = "  <== selected" if c in selected else ""
        lines.append(f"{'  ' * depth}cluster {c}: {sizes[c]} pts, born at d={born}, "
                     f"stability={stab[c]:.4g}{mark}")
        for k in sorted(kids[c]):
            walk(k, depth + 1)

    walk(tree.root, 0)
    return "\n".join(lines)
