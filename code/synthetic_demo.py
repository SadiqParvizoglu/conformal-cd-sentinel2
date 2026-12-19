"""Synthetic sanity run: S1 (exchangeable) and a shift scenario, all methods.

Usage: python scripts/synthetic_demo.py   (run from the repo root with PYTHONPATH=.)
"""
import numpy as np

from ccd import calibrate as C
from ccd.data import random_splits, synthetic_scene, tile_scene
from ccd.risks import make_grid, risk_curves

GRID = make_grid(400)
ALPHA, DELTA = 0.01, 0.1
NOISE, SHIFT = 2.2, 0.6


def pool(n, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    tiles = []
    for s in range(n):
        sc, y = synthetic_scene(rng, shift=shift, noise=NOISE)
        tiles += tile_scene(sc, y, scene_id=s)
    return risk_curves([(t["scores"], t["labels"]) for t in tiles], GRID)


def sub(c, i):
    return {k: v[i] for k, v in c.items()}


def methods(cal):
    return {"fixed 0.5": C.fixed(GRID), "best-F1": C.best_f1(cal),
            "pixel quantile": C.pixel_quantile(cal, ALPHA),
            "CRC (tile)": C.crc(cal["fpr"], ALPHA),
            "LTT (tile)": C.ltt(cal["fpr"], ALPHA, DELTA)}


clean = pool(30)
shifted = pool(15, shift=SHIFT, seed=99)
n = clean["fpr"].shape[0]
rows = {}
for cal_i, test_i in random_splits(n, 240, 200, seed=7):
    cal, test = sub(clean, cal_i), sub(clean, test_i)
    for name, k in methods(cal).items():
        r = rows.setdefault(name, {"s1": [], "sh": []})
        r["s1"].append(C.evaluate(test, k))
        r["sh"].append(C.evaluate(shifted, k))

print(f"alpha={ALPHA}, delta={DELTA}, tiles={n}, 200 splits\n")
print(f"{'method':16s} {'S1 meanFPR':>10s} {'S1 viol%':>8s} {'S1 recall':>9s} {'shift meanFPR':>13s} {'shift viol%':>11s} {'shift recall':>12s}")
for name, r in rows.items():
    def agg(lst):
        risk = np.array([d['risk'] for d in lst]); rec = np.array([d['recall'] for d in lst])
        return risk.mean(), 100 * (risk > ALPHA).mean(), rec.mean()
    a, b = agg(r["s1"]), agg(r["sh"])
    print(f"{name:16s} {a[0]:10.4f} {a[1]:8.1f} {a[2]:9.3f} {b[0]:13.4f} {b[1]:11.1f} {b[2]:12.3f}")
