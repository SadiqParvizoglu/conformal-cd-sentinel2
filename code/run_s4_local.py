"""S4: local recalibration with m labelled tiles from the new city (label budget).

Reuses run_shift_s2.py (same folder). For each run, held-out city, budget m and
repeat r: m random tiles of the held-out city are labelled (calibration), the
rest of that city is the test set. Methods:
  Local CRC / Local LTT  use only the m local tiles
  City-CP                uses only the other 9 cities (no local labels), same test tiles
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_shift_s2 import ALPHAS, DELTA, city_cp, crc, load, ltt, make_grid  # noqa: E402

BUDGETS = [5, 10, 20, 50]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tile", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grid = make_grid()
    G = len(grid)
    rng = np.random.default_rng(20270101)
    rows = []
    for run in a.runs:
        name = os.path.basename(run.rstrip("/"))
        print("işlənir:", name, flush=True)
        fpr, tp, npos, city, _ = load(run, a.tile, grid)
        for c in np.unique(city):
            src, idx = city != c, np.flatnonzero(city == c)
            kcity = {al: city_cp(fpr[src], city[src], al, DELTA) for al in ALPHAS}
            for m in BUDGETS:
                if len(idx) < m + 5:
                    continue
                for r in range(a.repeats):
                    perm = rng.permutation(idx)
                    cal, tst = perm[:m], perm[m:]
                    for al in ALPHAS:
                        ks = {"Local CRC": crc(fpr[cal], al), "Local LTT": ltt(fpr[cal], al, DELTA),
                              "City-CP": kcity[al]}
                        for meth, k in ks.items():
                            t = tp[tst, k].sum()
                            rows.append({"run": name, "city": c, "m": m, "rep": r, "alpha": al,
                                         "method": meth, "risk": float(fpr[tst, k].mean()),
                                         "recall": float(t / max(npos[tst].sum(), 1)),
                                         "trivial": bool(k >= G - 1 or t == 0)})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    df["pozulma"] = df.risk > df.alpha
    t = df.groupby(["alpha", "m", "method"]).agg(
        pozulma=("pozulma", "mean"), recall=("recall", "mean"), trivial=("trivial", "mean"))
    print("\nS4 (yeni şəhərdən m etiketli kafel; 3 detektor x 3 seed ortalaması):")
    print(t.unstack("method").round(2).to_string())


if __name__ == "__main__":
    main()
