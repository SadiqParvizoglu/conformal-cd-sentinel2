"""S3 inference: apply OSCD-trained detectors to RaVÆn (cross-dataset shift).

For each RaVÆn location: pre = second-to-last S2 date, post = last date (the date of
changes/<date>.tif). Bands 0-12 = B1..B12 with B8A (same order as OSCD), /10000, clipped.
Invalid pixels (NaN, QA60 cloud, cloud probability >= 50 in either date, label == 2)
get label 255 and are dropped later.
Writes <run>/ravaen_preds/<event>__<location>.npz with scores (float16), labels (uint8).
"""
import argparse
import glob
import json
import os
import sys
import zipfile

import numpy as np
import tifffile
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models  # noqa: E402
from predict import predict_scene  # noqa: E402


def extract(zdir, root):
    for z in sorted(glob.glob(os.path.join(zdir, "*.zip"))):
        zf = zipfile.ZipFile(z)
        names = [n for n in zf.namelist() if not n.endswith("/")]
        locs = sorted({tuple(n.split("/")[:2]) for n in names if n.count("/") >= 3})
        want = []
        for ev, loc in locs:
            s2 = sorted(n for n in names if n.startswith(f"{ev}/{loc}/S2/") and n.endswith(".tif"))
            ch = sorted(n for n in names if n.startswith(f"{ev}/{loc}/changes/") and n.endswith(".tif"))
            if len(s2) >= 2 and ch:
                want += s2[-2:] + ch[-1:]
        todo = [n for n in want if not os.path.exists(os.path.join(root, n))]
        print(f"{os.path.basename(z)}: {len(locs)} yer, {len(todo)} fayl çıxarılır", flush=True)
        zf.extractall(root, todo)


def locations(root):
    out = []
    for loc_dir in sorted(glob.glob(os.path.join(root, "*", "*"))):
        s2 = sorted(glob.glob(os.path.join(loc_dir, "S2", "*.tif")))
        ch = sorted(glob.glob(os.path.join(loc_dir, "changes", "*.tif")))
        if len(s2) >= 2 and ch:
            out.append((loc_dir, s2[-2], s2[-1], ch[-1]))
    return out


def read_pair(pre, post, lab):
    a, b = tifffile.imread(pre).astype(np.float32), tifffile.imread(post).astype(np.float32)
    y = tifffile.imread(lab).astype(np.uint8)
    bad = (~np.isfinite(a[..., :13]).all(-1)) | (~np.isfinite(b[..., :13]).all(-1))
    for x in (a, b):
        bad |= np.nan_to_num(x[..., 13]) > 0
        bad |= np.nan_to_num(x[..., 14]) >= 50
    bad |= y == 2
    y = np.where(bad, 255, (y == 1).astype(np.uint8)).astype(np.uint8)
    f = lambda x: np.clip(np.nan_to_num(x[..., :13]) / 10000.0, 0, 1).transpose(2, 0, 1)
    return f(a), f(b), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", required=True)
    ap.add_argument("--root", default="/content/ravaen")
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    extract(a.zips, a.root)
    locs = locations(a.root)
    print(f"{len(locs)} yer tapıldı", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for run in a.runs:
        cfg = json.load(open(os.path.join(run, "config.json")))
        name = cfg.get("model") or os.path.basename(run.rstrip("/")).rsplit("_s", 1)[0]
        mean, std = np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)
        model = models.build(name, len(mean), False).to(device)
        model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=device))
        od = os.path.join(run, "ravaen_preds")
        os.makedirs(od, exist_ok=True)
        for loc_dir, pre, post, lab in locs:
            key = "__".join(loc_dir.rstrip("/").split("/")[-2:])
            x1, x2, y = read_pair(pre, post, lab)
            n = lambda x: ((x - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
            with torch.no_grad():
                p = predict_scene(model, n(x1), n(x2), device)
            np.savez_compressed(os.path.join(od, key + ".npz"), scores=p.astype(np.float16), labels=y)
        print(f"{os.path.basename(run)}: {len(locs)} yer yazıldı", flush=True)


if __name__ == "__main__":
    main()
