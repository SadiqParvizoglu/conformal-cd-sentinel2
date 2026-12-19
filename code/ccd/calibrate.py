"""Threshold calibration: conformal risk control, Learn-then-Test and baselines.

Every method takes calibration risk curves of shape (n, G) on an ascending
threshold grid and returns an index k into that grid (predict = score >= grid[k]).
Losses are assumed bounded in [0, B]. Larger thresholds predict less change, so
FPR curves are non-increasing in k.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom


# ---------------------------------------------------------------- CRC family
def crc(L: np.ndarray, alpha: float, B: float = 1.0) -> int:
    """Conformal risk control (Angelopoulos et al.): E[L_test(lambda_hat)] <= alpha.

    lambda_hat = inf{lambda : n/(n+1) * Rhat_n(lambda) + B/(n+1) <= alpha}.
    Requires a loss that is non-increasing in lambda (e.g. FPR).
    """
    n = L.shape[0]
    bound = n / (n + 1) * L.mean(axis=0) + B / (n + 1)
    ok = np.flatnonzero(bound <= alpha)
    # monotone loss -> feasible set is a suffix; take its first element.
    # If nothing is feasible (n too small for alpha), return the last index.
    return int(ok[0]) if ok.size else L.shape[1] - 1


def weighted_crc(L: np.ndarray, w_cal: np.ndarray, w_test: float, alpha: float,
                 B: float = 1.0) -> int:
    """Weighted CRC for covariate shift (likelihood-ratio weights test/cal)."""
    W = w_cal.sum() + w_test
    bound = (w_cal[:, None] * L).sum(axis=0) / W + B * w_test / W
    ok = np.flatnonzero(bound <= alpha)
    return int(ok[0]) if ok.size else L.shape[1] - 1


def mondrian_crc(L: np.ndarray, groups_cal: np.ndarray, alpha: float,
                 B: float = 1.0) -> dict:
    """Group-conditional CRC: one threshold index per group label."""
    return {g: crc(L[groups_cal == g], alpha, B) for g in np.unique(groups_cal)}


def crc_min_n(alpha: float, B: float = 1.0) -> int:
    """Smallest calibration size for which CRC can return a non-trivial threshold."""
    return math.ceil(B / alpha - 1)


# ---------------------------------------------------------------- Learn-then-Test
def hb_pvalue(rhat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for H0: R > alpha, losses in [0, 1]."""
    a = min(rhat, alpha)
    if a <= 0:
        h1 = math.log(1.0 / (1.0 - alpha))
    else:
        h1 = a * math.log(a / alpha) + (1 - a) * math.log((1 - a) / (1 - alpha))
    p_h = math.exp(-n * h1)
    p_b = math.e * binom.cdf(math.ceil(n * rhat), n, alpha)
    return float(min(1.0, p_h, p_b))


def ltt(L: np.ndarray, alpha: float, delta: float) -> int:
    """Learn-then-Test with fixed-sequence testing from the largest threshold down.

    Guarantees P(R(lambda_hat) <= alpha) >= 1 - delta for any bounded loss in [0, 1]
    (monotonicity not needed; the testing order is fixed in advance).
    """
    n, G = L.shape
    rhat = L.mean(axis=0)
    chosen = G - 1
    for k in range(G - 1, -1, -1):
        if hb_pvalue(float(rhat[k]), n, alpha) <= delta:
            chosen = k
        else:
            break
    return chosen


# ---------------------------------------------------------------- baselines
def fixed(grid: np.ndarray, t: float = 0.5) -> int:
    return int(np.searchsorted(grid, t, side="left"))


def best_f1(curves: dict) -> int:
    """Threshold maximising pooled F1 on the calibration tiles."""
    tp = curves["tp"].sum(axis=0)
    fp = curves["fp"].sum(axis=0)
    fn = curves["n_pos"].sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return int(np.argmax(f1))


def pixel_quantile(curves: dict, alpha: float) -> int:
    """Naive pixel-level control: pooled calibration FPR <= alpha.

    Treats pixels as i.i.d. and ignores the finite-sample correction.
    """
    pooled = curves["fp"].sum(axis=0) / max(curves["n_neg"].sum(), 1)
    ok = np.flatnonzero(pooled <= alpha)
    return int(ok[0]) if ok.size else pooled.size - 1


# ---------------------------------------------------------------- evaluation
def evaluate(curves_test: dict, k: int, risk: str = "fpr") -> dict:
    """Realised test risk (mean over tiles), pooled recall and trivial flag."""
    tp = curves_test["tp"][:, k].sum()
    recall = tp / max(curves_test["n_pos"].sum(), 1)
    G = curves_test[risk].shape[1]
    return {"risk": float(curves_test[risk][:, k].mean()),
            "recall": float(recall),
            "trivial": bool(k >= G - 1 or tp == 0)}
