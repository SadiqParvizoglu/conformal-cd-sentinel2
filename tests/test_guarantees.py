"""Synthetic checks that the guarantees hold under exchangeability (S1)
and visibly break under shift (S2-like), before any real data is used."""
import numpy as np
import pytest

from ccd import calibrate as C
from ccd.data import random_splits, synthetic_scene, tile_scene
from ccd.risks import make_grid, risk_curves, object_fdp_curve

GRID = make_grid(400)


def _pool(n_scenes, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    tiles = []
    for s in range(n_scenes):
        sc, y = synthetic_scene(rng, shift=shift)
        tiles += tile_scene(sc, y, scene_id=s, size=128)
    return risk_curves([(t["scores"], t["labels"]) for t in tiles], GRID)


@pytest.fixture(scope="module")
def pool():
    return _pool(30)  # 30 scenes x 16 tiles = 480 tiles


def _subset(curves, idx):
    return {k: v[idx] for k, v in curves.items()}


def test_fpr_curve_monotone(pool):
    assert np.all(np.diff(pool["fpr"], axis=1) <= 1e-12)


def test_crc_controls_mean_fpr(pool):
    alpha, risks = 0.01, []
    n = pool["fpr"].shape[0]
    for cal, test in random_splits(n, 240, n_splits=200, seed=1):
        k = C.crc(pool["fpr"][cal], alpha)
        risks.append(C.evaluate(_subset(pool, test), k)["risk"])
    # E over splits of the test risk must be <= alpha (+ Monte Carlo slack)
    assert np.mean(risks) <= alpha + 0.002


def test_ltt_controls_fpr_with_high_probability(pool):
    alpha, delta, viol = 0.01, 0.1, []
    n = pool["fpr"].shape[0]
    for cal, test in random_splits(n, 240, n_splits=200, seed=2):
        k = C.ltt(pool["fpr"][cal], alpha, delta)
        viol.append(C.evaluate(_subset(pool, test), k)["risk"] > alpha)
    assert np.mean(viol) <= delta + 0.05


def test_ltt_controls_fdp(pool):
    alpha, delta, viol = 0.2, 0.1, []
    n = pool["fdp"].shape[0]
    for cal, test in random_splits(n, 240, n_splits=200, seed=3):
        k = C.ltt(pool["fdp"][cal], alpha, delta)
        viol.append(C.evaluate(_subset(pool, test), k, "fdp")["risk"] > alpha)
    assert np.mean(viol) <= delta + 0.05


def test_crc_min_n():
    assert C.crc_min_n(0.005) == 199
    L = np.zeros((100, GRID.size))
    assert C.crc(L, 0.005) == GRID.size - 1  # infeasible -> trivial


def test_shift_breaks_plain_crc(pool):
    """Calibrate on clean scenes, test on shifted ones: violation expected."""
    shifted = _pool(10, shift=1.5, seed=99)
    k = C.crc(pool["fpr"], 0.01)
    assert C.evaluate(shifted, k)["risk"] > 0.01


def test_object_fdp_runs():
    rng = np.random.default_rng(5)
    s, y = synthetic_scene(rng, size=128)
    curve = object_fdp_curve(s, y, np.linspace(0, 1, 11))
    assert curve.shape == (11,) and np.all((curve >= 0) & (curve <= 1))
