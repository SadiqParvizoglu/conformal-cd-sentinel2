"""Per-tile risk curves over a threshold grid.

A tile is a pair (scores, labels): float scores in [0, 1] and binary labels
(1 = change, 0 = no change). Invalid pixels must be removed (or masked) before.

All curves have shape (n_tiles, n_grid) and are evaluated at
prediction = (score >= lambda).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def make_grid(n: int = 1000, dense_low: float = 0.05) -> np.ndarray:
    """Threshold grid on [0, 1], denser near 0 (half of the points below dense_low).

    Ends with a value just above 1 so that "predict nothing" is always available.
    """
    low = np.geomspace(1e-6, dense_low, n // 2)
    high = np.linspace(dense_low, 1.0, n - n // 2 + 1)[1:]
    return np.concatenate([[0.0], low, high, [1.0 + 1e-9]])


def _count_ge(sorted_vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Number of values >= each grid point (sorted_vals ascending)."""
    return sorted_vals.size - np.searchsorted(sorted_vals, grid, side="left")


def tile_counts(scores: np.ndarray, labels: np.ndarray, grid: np.ndarray):
    """Return (fp, tp, n_neg, n_pos) for one tile; fp/tp are arrays over grid."""
    s = scores.ravel()
    y = labels.ravel().astype(bool)
    neg = np.sort(s[~y])
    pos = np.sort(s[y])
    return _count_ge(neg, grid), _count_ge(pos, grid), neg.size, pos.size


def risk_curves(tiles, grid: np.ndarray) -> dict:
    """Compute FPR, FDP and recall curves for every tile.

    Returns a dict of arrays (n_tiles, n_grid): fpr, fdp, recall, and the raw
    fp, tp counts plus n_neg, n_pos (n_tiles,) for pooled metrics.
    """
    fp, tp, nn, npos = [], [], [], []
    for scores, labels in tiles:
        a, b, c, d = tile_counts(scores, labels, grid)
        fp.append(a); tp.append(b); nn.append(c); npos.append(d)
    fp = np.asarray(fp, dtype=np.float64)
    tp = np.asarray(tp, dtype=np.float64)
    nn = np.asarray(nn, dtype=np.float64)
    npos = np.asarray(npos, dtype=np.float64)
    fpr = fp / np.maximum(nn, 1)[:, None]
    fdp = fp / np.maximum(fp + tp, 1)
    recall = np.where(npos[:, None] > 0, tp / np.maximum(npos, 1)[:, None], np.nan)
    return {"fpr": fpr, "fdp": fdp, "recall": recall, "fp": fp, "tp": tp,
            "n_neg": nn, "n_pos": npos}


def object_fdp_curve(scores: np.ndarray, labels: np.ndarray, grid: np.ndarray,
                     min_size: int = 4) -> np.ndarray:
    """Object-level false discovery proportion for one tile over a (coarse) grid.

    Predicted connected components (8-connectivity) smaller than min_size are
    dropped. A component is false if it overlaps no changed pixel.
    """
    structure = np.ones((3, 3), dtype=bool)
    y = labels.astype(bool)
    out = np.zeros(grid.size)
    for k, lam in enumerate(grid):
        comp, n = ndimage.label(scores >= lam, structure=structure)
        if n == 0:
            continue
        sizes = np.bincount(comp.ravel(), minlength=n + 1)[1:]
        hit = np.bincount(comp.ravel(), weights=y.ravel(), minlength=n + 1)[1:] > 0
        keep = sizes >= min_size
        n_keep = keep.sum()
        if n_keep:
            out[k] = (keep & ~hit).sum() / n_keep
    return out
