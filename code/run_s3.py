"""S3 on RaVÆn: cross-dataset (OSCD -> RaVÆn), leave-one-location-out, leave-one-event-type-out.

Reads <run>/preds/*.npz (OSCD) and <run>/ravaen_preds/<event>__<loc>.npz (label 255 = invalid).
Risk = pixel FPR over valid unchanged pixels, averaged over the 64-px tiles of a test location.
A violation = location mean FPR > alpha. City-CP treats cities/locations as exchangeable units.
"""
import argparse
import glob
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import binom

ALPHAS = [0.005, 0.01, 0.02]
DELTA = 0.1


def make_grid(n=1000, dense_low=0.05):
    low = np.geomspace(1e-6, dense_low, n // 2)
    high = np.linspace(dense_low, 1.0, n - n // 2 + 1)[1:]
    return np.concatenate([[0.0], low, high, [1.0 + 1e-9]])


def load(folder, size, grid, min_valid=0.5):
    fpr, fp, nneg, tp, npos, grp = [], [], [], [], [], []
    for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        d = np.load(path)
        S, Y = d["scores"].astype(np.float32), d["labels"]
        H, W = Y.shape
        for i in range(0, H - size + 1, size):
            for j in range(0, W - size + 1, size):
                s = S[i:i + size, j:j + size].ravel()
                y = Y[i:i + size, j:j + size].ravel()
                v = y != 255
                if v.mean() < min_valid:
                    continue
                s, y = s[v], y[v].astype(bool)
                neg, pos = np.sort(s[~y]), np.sort(s[y])
                f = neg.size - np.searchsorted(neg, grid, side="left")
                fp.append(f); nneg.append(neg.size); fpr.append(f / max(neg.size, 1))
                tp.append(pos.size - np.searchsorted(pos, grid, side="left")); npos.append(pos.size)
                grp.append(name)
    return {"fpr": np.array(fpr), "fp": np.array(fp, float), "nneg": np.array(nneg, float),
            "tp": np.array(tp, float), "npos": np.array(npos, float), "grp": np.array(grp)}


def cat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in a}


def sub(c, m):
    return {k: v[m] for k, v in c.items()}


def crc(L, alpha):
    n = L.shape[0]
    ok = np.flatnonzero(n / (n + 1) * L.mean(0) + 1 / (n + 1) <= alpha)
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
    G = L.shape[1]
    crit = []
    for g in np.unique(groups):
        R = np.minimum.accumulate(L[groups == g].mean(0))
        ok = np.flatnonzero(R <= alpha)
        crit.append(ok[0] if ok.size else G - 1)
    K = len(crit)
    rank = math.ceil((K + 1) * (1 - delta))
    return G - 1 if rank > K else int(np.sort(crit)[rank - 1])


def methods(cal, grid, alpha):
    tp, fp = cal["tp"].sum(0), cal["fp"].sum(0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + (cal["npos"].sum() - tp), 1)
    pooled = fp / max(cal["nneg"].sum(), 1)
    okq = np.flatnonzero(pooled <= alpha)
    return {"CRC": crc(cal["fpr"], alpha), "LTT": ltt(cal["fpr"], alpha, DELTA),
            "City-CP": city_cp(cal["fpr"], cal["grp"], alpha, DELTA),
            "best-F1": int(np.argmax(f1)), "fixed 0.5": int(np.searchsorted(grid, 0.5)),
            "pixel quantile": int(okq[0]) if okq.size else len(grid) - 1}


def evaluate(rows, scen, run, cal, test, grid):
    G = len(grid)
    for g in np.unique(test["grp"]):
        t = sub(test, test["grp"] == g)
        for a in ALPHAS:
            for m, k in methods(cal, grid, a).items():
                hit = t["tp"][:, k].sum()
                rows.append({"scenario": scen, "run": run, "test": g, "alpha": a, "method": m,
                             "K": len(np.unique(cal["grp"])), "risk": float(t["fpr"][:, k].mean()),
                             "recall": float(hit / max(t["npos"].sum(), 1)),
                             "trivial": bool(k >= G - 1 or hit == 0)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tile", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grid = make_grid()
    rows = []
    for run in a.runs:
        name = os.path.basename(run.rstrip("/"))
        print("işlənir:", name, flush=True)
        osc = load(os.path.join(run, "preds"), a.tile, grid)
        rav = load(os.path.join(run, "ravaen_preds"), a.tile, grid)
        ev = np.array([g.split("__")[0] for g in rav["grp"]])
        evaluate(rows, "A: OSCD->RaVÆn", name, osc, rav, grid)
        for g in np.unique(rav["grp"]):
            m = rav["grp"] == g
            evaluate(rows, "B: yer-çıxar", name, sub(rav, ~m), sub(rav, m), grid)
        for e in np.unique(ev):
            m = ev == e
            evaluate(rows, "C: hadisə-növü-çıxar", name, sub(rav, ~m), sub(rav, m), grid)
            evaluate(rows, "D: OSCD+RaVÆn, növ-çıxar", name, cat(osc, sub(rav, ~m)), sub(rav, m), grid)
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"\nRaVÆn: {len(np.unique(rav['grp']))} yer, {len(rav['grp'])} kafel (son qaçış)")
    df["pozulma"] = df.risk > df.alpha
    t = df.groupby(["scenario", "alpha", "method"]).agg(
        K=("K", "median"), pozulma=("pozulma", "mean"), recall=("recall", "mean"), trivial=("trivial", "mean"))
    with pd.option_context("display.width", 200):
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
