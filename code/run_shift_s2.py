"""S2 (leave-one-city-out) with shift-aware calibration, over many runs.

Self-contained (numpy, scipy, scikit-learn) so it can be pasted into Colab as one cell.

Methods (FPR risk, per held-out city):
  CRC           tile-exchangeable conformal risk control (baseline, from S1)
  LTT           Learn-then-Test, Hoeffding-Bentkus, fixed sequence (baseline)
  City-CP       cities as the exchangeable unit: per calibration city k take the
                smallest threshold whose city-mean FPR <= alpha, then the
                ceil((K+1)(1-delta))-th smallest of those K thresholds.
                Guarantee: P(new-city FPR <= alpha) >= 1 - delta if cities are
                exchangeable. Needs K >= 1/delta - 1 cities (9 for delta = 0.1).
  Weighted CRC  covariate-shift CRC with tile weights from a classifier that
                separates calibration tiles from the (unlabelled) target tiles
                on score-distribution features. Heuristic: weights are estimated.

Usage: python run_shift_s2.py --runs DIR1 DIR2 ... --tile 64 --out results.csv
Each DIR holds preds/<city>.npz with arrays scores, labels.
"""
from __future__ import annotations

import argparse
import glob
import math
import os

import numpy as np
from scipy.stats import binom

ALPHAS = [0.005, 0.01, 0.02]
DELTA = 0.1


def make_grid(n=1000, dense_low=0.05):
    low = np.geomspace(1e-6, dense_low, n // 2)
    high = np.linspace(dense_low, 1.0, n - n // 2 + 1)[1:]
    return np.concatenate([[0.0], low, high, [1.0 + 1e-9]])


def load(run, size, grid):
    fpr, tp, npos, city, feats = [], [], [], [], []
    for path in sorted(glob.glob(os.path.join(run, "preds", "*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        d = np.load(path)
        S, Y = d["scores"], d["labels"].astype(bool)
        H, W = Y.shape
        for i in range(0, H - size + 1, size):
            for j in range(0, W - size + 1, size):
                s = S[i:i + size, j:j + size].ravel()
                y = Y[i:i + size, j:j + size].ravel()
                neg, pos = np.sort(s[~y]), np.sort(s[y])
                fp = neg.size - np.searchsorted(neg, grid, side="left")
                fpr.append(fp / max(neg.size, 1))
                tp.append(pos.size - np.searchsorted(pos, grid, side="left"))
                npos.append(pos.size)
                city.append(name)
                q = np.quantile(s, [0.5, 0.9, 0.99])
                feats.append([s.mean(), s.std(), *q, (s >= 0.5).mean()])
    return (np.array(fpr), np.array(tp, float), np.array(npos, float),
            np.array(city), np.array(feats))


def crc(L, alpha):
    n = L.shape[0]
    ok = np.flatnonzero(n / (n + 1) * L.mean(0) + 1 / (n + 1) <= alpha)
    return int(ok[0]) if ok.size else L.shape[1] - 1


def weighted_crc(L, w, w_test, alpha):
    W = w.sum() + w_test
    ok = np.flatnonzero((w[:, None] * L).sum(0) / W + w_test / W <= alpha)
    return int(ok[0]) if ok.size else L.shape[1] - 1


def hb_p(r, n, a):
    m = min(r, a)
    h = math.log(1 / (1 - a)) if m <= 0 else m * math.log(m / a) + (1 - m) * math.log((1 - m) / (1 - a))
    return min(1.0, math.exp(-n * h), math.e * binom.cdf(math.ceil(n * r), n, a))


def ltt(L, alpha, delta):
    n, G = L.shape
    r = L.mean(0)
    k = G - 1
    for j in range(G - 1, -1, -1):
        if hb_p(float(r[j]), n, alpha) <= delta:
            k = j
        else:
            break
    return k


def city_cp(L, groups, alpha, delta):
    """Group-level split conformal on per-city critical thresholds."""
    G = L.shape[1]
    crit = []
    for g in np.unique(groups):
        R = np.minimum.accumulate(L[groups == g].mean(0))  # enforce non-increasing
        ok = np.flatnonzero(R <= alpha)
        crit.append(ok[0] if ok.size else G - 1)
    K = len(crit)
    rank = math.ceil((K + 1) * (1 - delta))
    if rank > K:
        return G - 1
    return int(np.sort(crit)[rank - 1])


def shift_weights(f_cal, f_tst, clip=20.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([f_cal, f_tst])
    z = np.r_[np.zeros(len(f_cal)), np.ones(len(f_tst))]
    X = StandardScaler().fit_transform(X)
    p = LogisticRegression(max_iter=1000).fit(X, z).predict_proba(X)[:, 1]
    p = np.clip(p, 1e-3, 1 - 1e-3)
    w = p / (1 - p) * len(f_cal) / len(f_tst)
    w = np.clip(w / np.median(w[: len(f_cal)]), 1 / clip, clip)
    return w[: len(f_cal)], float(np.median(w[len(f_cal):]))


def run_one(run, size, grid):
    fpr, tp, npos, city, feats = load(run, size, grid)
    G = len(grid)
    rows = []
    for c in np.unique(city):
        cal, tst = city != c, city == c
        w_cal, w_tst = shift_weights(feats[cal], feats[tst])
        for a in ALPHAS:
            ks = {"CRC": crc(fpr[cal], a), "LTT": ltt(fpr[cal], a, DELTA),
                  "City-CP": city_cp(fpr[cal], city[cal], a, DELTA),
                  "Weighted CRC": weighted_crc(fpr[cal], w_cal, w_tst, a)}
            for m, k in ks.items():
                t = tp[tst, k].sum()
                rows.append({"run": os.path.basename(run.rstrip("/")), "city": c, "alpha": a,
                             "method": m, "risk": float(fpr[tst, k].mean()),
                             "recall": float(t / max(npos[tst].sum(), 1)),
                             "trivial": bool(k >= G - 1 or t == 0)})
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tile", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grid = make_grid()
    rows = []
    for r in a.runs:
        print("işlənir:", os.path.basename(r.rstrip("/")), flush=True)
        rows += run_one(r, a.tile, grid)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    df["model"] = df.run.str.replace(r"_s\d+$", "", regex=True)
    df["pozulma"] = df.risk > df.alpha
    t = df.groupby(["alpha", "method", "model"]).agg(
        pozulma=("pozulma", "mean"), recall=("recall", "mean"), trivial=("trivial", "mean"))
    print("\nS2 (yeni şəhər, FPR), sürüşməyə həssas üsullar, seed ortalaması:")
    print(t.unstack("model").round(2).to_string())


if __name__ == "__main__":
    main()
