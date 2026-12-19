"""S1 (random tile splits) and S2 (leave-one-city-out) on exported OSCD probability maps.

Usage (from the repo root):
    PYTHONPATH=. python scripts/run_oscd_calibration.py --preds runs/fcef_s42/preds --out results/fcef_s42

Writes s1.csv, s2.csv and prints a summary. CPU only; no GPU needed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import numpy as np

from ccd import calibrate as C
from ccd.data import leave_one_group_out, random_splits, tile_scene
from ccd.risks import make_grid, risk_curves

FPR_ALPHAS = [0.005, 0.01, 0.02]
FDP_ALPHAS = [0.1, 0.2, 0.3]
DELTA = 0.1


def load_tiles(preds_dir, size):
    tiles = []
    for path in sorted(glob.glob(os.path.join(preds_dir, "*.npz"))):
        city = os.path.splitext(os.path.basename(path))[0]
        d = np.load(path)
        tiles += tile_scene(d["scores"], d["labels"], scene_id=city, size=size)
    return tiles


def sub(c, i):
    return {k: v[i] for k, v in c.items()}


def methods(cal, grid, risk, alpha):
    # CRC is only valid for monotone losses (FPR); FDP uses LTT only.
    out = {"LTT": C.ltt(cal[risk], alpha, DELTA)}
    if risk == "fpr":
        out["CRC"] = C.crc(cal[risk], alpha)
        out.update({"fixed 0.5": C.fixed(grid), "best-F1": C.best_f1(cal),
                    "pixel quantile": C.pixel_quantile(cal, alpha)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20270101)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    grid = make_grid(1000)
    tiles = load_tiles(args.preds, args.tile)
    curves = risk_curves([(t["scores"], t["labels"]) for t in tiles], grid)
    cities = np.array([t["scene"] for t in tiles])
    n = len(tiles)
    print(f"{n} tiles from {len(set(cities))} cities; CRC needs n_cal >= "
          f"{C.crc_min_n(min(FPR_ALPHAS))} for alpha={min(FPR_ALPHAS)}")

    rows = []
    for split_id, (cal_i, test_i) in enumerate(random_splits(n, n // 2, args.splits, args.seed)):
        cal, test = sub(curves, cal_i), sub(curves, test_i)
        for risk, alphas in (("fpr", FPR_ALPHAS), ("fdp", FDP_ALPHAS)):
            for alpha in alphas:
                for name, k in methods(cal, grid, risk, alpha).items():
                    e = C.evaluate(test, k, risk)
                    rows.append({"scenario": "S1", "split": split_id, "risk_type": risk,
                                 "alpha": alpha, "method": name, "threshold": float(grid[k]), **e})
    with open(os.path.join(args.out, "s1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    rows2 = []
    for city, cal_i, test_i in leave_one_group_out(cities):
        cal, test = sub(curves, cal_i), sub(curves, test_i)
        for risk, alphas in (("fpr", FPR_ALPHAS), ("fdp", FDP_ALPHAS)):
            for alpha in alphas:
                for name, k in methods(cal, grid, risk, alpha).items():
                    e = C.evaluate(test, k, risk)
                    rows2.append({"scenario": "S2", "held_out": city, "risk_type": risk,
                                  "alpha": alpha, "method": name, "threshold": float(grid[k]), **e})
    with open(os.path.join(args.out, "s2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows2[0].keys()); w.writeheader(); w.writerows(rows2)

    print("\nS1 summary (mean test risk | violation rate | recall | trivial rate)")
    for risk, alphas in (("fpr", FPR_ALPHAS), ("fdp", FDP_ALPHAS)):
        for alpha in alphas:
            for name in sorted({r["method"] for r in rows if r["risk_type"] == risk}):
                sel = [r for r in rows if r["risk_type"] == risk and r["alpha"] == alpha and r["method"] == name]
                rk = np.array([r["risk"] for r in sel])
                print(f"{risk} a={alpha:<6} {name:15s} {rk.mean():.4f} | {np.mean(rk > alpha):5.1%} | "
                      f"{np.mean([r['recall'] for r in sel]):.3f} | {np.mean([r['trivial'] for r in sel]):5.1%}")


if __name__ == "__main__":
    main()
