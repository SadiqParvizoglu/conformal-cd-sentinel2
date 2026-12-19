"""Tiling, locked splits and a synthetic scene generator for testing."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def tile_scene(scores, labels, valid=None, size: int = 128, scene_id=None,
               min_valid: float = 0.5):
    """Cut a scene into non-overlapping size x size tiles.

    Pixels with valid == False are dropped from each tile. Tiles with less than
    min_valid of valid pixels are skipped. Returns a list of dicts.
    """
    H, W = labels.shape
    if valid is None:
        valid = np.ones_like(labels, dtype=bool)
    out = []
    for i in range(0, H - size + 1, size):
        for j in range(0, W - size + 1, size):
            v = valid[i:i + size, j:j + size]
            if v.mean() < min_valid:
                continue
            s = scores[i:i + size, j:j + size]
            y = labels[i:i + size, j:j + size]
            out.append({"scene": scene_id, "row": i, "col": j,
                        "scores": s, "labels": y, "valid": v})
    return out


def random_splits(n: int, n_cal: int, n_splits: int = 100, seed: int = 20270101):
    """Locked random calibration/test splits over a fixed tile pool."""
    rng = np.random.default_rng(seed)
    for _ in range(n_splits):
        perm = rng.permutation(n)
        yield perm[:n_cal], perm[n_cal:]


def leave_one_group_out(groups):
    """Yield (held_out_group, cal_idx, test_idx) for each group (city, event type)."""
    groups = np.asarray(groups)
    for g in np.unique(groups):
        yield g, np.flatnonzero(groups != g), np.flatnonzero(groups == g)


def synthetic_scene(rng, size=512, change_frac=0.04, shift=0.0, noise=1.0):
    """Synthetic scene with blob-shaped changes and spatially correlated scores.

    shift > 0 raises scores on unchanged pixels (a radiometric nuisance that
    produces extra false positives), mimicking domain shift.
    """
    field = ndimage.gaussian_filter(rng.standard_normal((size, size)), 6)
    thr = np.quantile(field, 1 - change_frac)
    labels = (field > thr).astype(np.uint8)
    nuis = ndimage.gaussian_filter(rng.standard_normal((size, size)), 3)
    nuis = nuis / nuis.std()
    logit = 4.0 * labels - 3.0 + noise * nuis + shift * (1 - labels) * (1 + nuis)
    scores = 1 / (1 + np.exp(-logit))
    return scores.astype(np.float32), labels
