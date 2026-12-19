"""Object-level FDP (S1, S2) and oracle recall (S2 OSCD, S3-B RaVÆn) for all runs.

Object FDP: predicted 8-connected components >= 4 px inside a 64-px tile; a component
is false if it touches no changed pixel. Non-monotone in the threshold, so CRC is not
used. City-CP uses the critical threshold inf{l : R(l') <= alpha for all l' >= l}.
Oracle: per test site, the smallest threshold whose site FPR <= alpha (uses test
labels; an upper bound on achievable recall, not a method).
Needs run_s3.py in the same folder.
"""
import argparse
import math
import os
import sys
import glob

import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_s3 import ALPHAS, DELTA, load, ltt, make_grid, sub  # noqa: E402

FDP_ALPHAS = [0.1, 0.2, 0.3]
ST = np.ones((3, 3), bool)


def obj_tiles(folder, size, grid, min_valid=0.5):
    ofdp, tp, npos, grp = [], [], [], []
    for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        name = os.path.splitext(os.path.basename(path))[0]
        d = np.load(path)
        S, Y = d["scores"].astype(np.float32), d["labels"]
        H, W = Y.shape
        for i in range(0, H - size + 1, size):
            for j in range(0, W - size + 1, size):
                s, y = S[i:i + size, j:j + size], Y[i:i + size, j:j + size]
                v = y != 255
                if v.mean() < 0.5:
                    continue
                s = np.where(v, s, 0.0)
                yy = (y == 1) & v
                r = np.zeros(len(grid))
                for k, lam in enumerate(grid):
                    comp, n = ndimage.label(s >= lam, structure=ST)
                    if n == 0:
                        break  # higher thresholds predict nothing either
                    lab = comp.ravel()
                    sizes = np.bincount(lab, minlength=n + 1)[1:]
                    hit = np.bincount(lab, weights=yy.ravel(), minlength=n + 1)[1:] > 0
                    keep = sizes >= 4
                    if keep.sum():
                        r[k] = (keep & ~hit).sum() / keep.sum()
                ps = np.sort(s[yy])
                ofdp.append(r); tp.append(ps.size - np.searchsorted(ps, grid, side="left"))
                npos.append(ps.size); grp.append(name)
    return {"fdp": np.array(ofdp), "tp": np.array(tp, float), "npos": np.array(npos, float),
            "grp": np.array(grp)}


def city_cp_sup(L, groups, alpha, delta):
    G = L.shape[1]
    crit = []
    for g in np.unique(groups):
        R = L[groups == g].mean(0)
        sup = np.maximum.accumulate(R[::-1])[::-1]  # sup over thresholds >= l
        ok = np.flatnonzero(sup <= alpha)
        crit.append(ok[0] if ok.size else G - 1)
    K = len(crit)
    rank = math.ceil((K + 1) * (1 - delta))
    return G - 1 if rank > K else int(np.sort(crit)[rank - 1])


def rec(t, k):
    return float(t["tp"][:, k].sum() / max(t["npos"].sum(), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tile", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cg = make_grid(100)
    fg = make_grid()
    rows = []
    for run in a.runs:
        name = os.path.basename(run.rstrip("/"))
        print("işlənir:", name, flush=True)
        ob = obj_tiles(os.path.join(run, "preds"), a.tile, cg)
        n, G = len(ob["grp"]), len(cg)
        rng = np.random.default_rng(20270101)
        for sp in range(100):
            perm = rng.permutation(n)
            cal, tst = sub(ob, perm[: n // 2]), sub(ob, perm[n // 2:])
            for al in FDP_ALPHAS:
                k = ltt(cal["fdp"], al, DELTA)
                rows.append({"part": "obyekt-FDP S1", "run": name, "alpha": al, "method": "LTT",
                             "risk": float(tst["fdp"][:, k].mean()), "recall": rec(tst, k),
                             "trivial": bool(k >= G - 1 or tst["tp"][:, k].sum() == 0)})
        for c in np.unique(ob["grp"]):
            m = ob["grp"] == c
            cal, tst = sub(ob, ~m), sub(ob, m)
            for al in FDP_ALPHAS:
                for meth, k in {"LTT": ltt(cal["fdp"], al, DELTA),
                                "City-CP": city_cp_sup(cal["fdp"], cal["grp"], al, DELTA)}.items():
                    rows.append({"part": "obyekt-FDP S2", "run": name, "alpha": al, "method": meth,
                                 "risk": float(tst["fdp"][:, k].mean()), "recall": rec(tst, k),
                                 "trivial": bool(k >= G - 1 or tst["tp"][:, k].sum() == 0)})
        for part, folder in (("oracle S2 OSCD", "preds"), ("oracle S3-B RaVÆn", "ravaen_preds")):
            cur = load(os.path.join(run, folder), a.tile, fg)
            for g in np.unique(cur["grp"]):
                t = sub(cur, cur["grp"] == g)
                R = np.minimum.accumulate(t["fpr"].mean(0))
                for al in ALPHAS:
                    ok = np.flatnonzero(R <= al)
                    k = int(ok[0]) if ok.size else len(fg) - 1
                    rows.append({"part": part, "run": name, "alpha": al, "method": "Oracle",
                                 "risk": float(t["fpr"][:, k].mean()), "recall": rec(t, k),
                                 "trivial": k >= len(fg) - 1})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    df["pozulma"] = df.risk > df.alpha
    t = df.groupby(["part", "alpha", "method"]).agg(
        pozulma=("pozulma", "mean"), risk=("risk", "mean"), recall=("recall", "mean"),
        trivial=("trivial", "mean"))
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
