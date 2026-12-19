"""Train one detector on OSCD and export probability maps for the OSCD test cities.

Example (Colab / Kaggle, one GPU):
    python detectors/train.py --model fcef --seed 42 \
        --images "/content/oscd/Onera Satellite Change Detection dataset - Images" \
        --train-labels "/content/oscd/Onera Satellite Change Detection dataset - Train Labels" \
        --test-labels "/content/oscd/Onera Satellite Change Detection dataset - Test Labels" \
        --out runs/fcef_s42

Outputs in --out: best.pt, log.csv, config.json, preds/<city>.npz (scores, labels).
The test cities are never used for training or model selection: two training
cities are held out for validation (checkpoint choice only).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models  # noqa: E402
import oscd  # noqa: E402
from predict import predict_scene  # noqa: E402


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def average_precision(scores, labels):
    order = np.argsort(-scores)
    y = labels[order].astype(np.float64)
    if y.sum() == 0:
        return float("nan")
    tp = np.cumsum(y)
    precision = tp / np.arange(1, y.size + 1)
    return float((precision * y).sum() / y.sum())


def dice_bce(logits, target, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + target.sum() + 1)
    return bce + dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fcef", "siamdiff", "bit", "ssl4eo"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--images", required=True)
    ap.add_argument("--train-labels", required=True)
    ap.add_argument("--test-labels", required=True)
    ap.add_argument("--bands", choices=["all", "10m"], default="all")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--iters", type=int, default=250, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-cities", type=int, default=2)
    ap.add_argument("--pretrained", action="store_true", help="ImageNet ResNet-18 for bit; SSL4EO-S12 for ssl4eo")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(os.path.join(args.out, "preds"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bands = oscd.BANDS_ALL if args.bands == "all" else oscd.BANDS_10M

    train_cities = oscd.cities_with_labels(args.images, args.train_labels)
    test_cities = oscd.cities_with_labels(args.images, args.test_labels)
    val_cities = train_cities[-args.val_cities:]   # fixed, documented choice
    fit_cities = train_cities[:-args.val_cities]

    fit = [oscd.load_city(args.images, args.train_labels, c, bands) for c in fit_cities]
    val = [oscd.load_city(args.images, args.train_labels, c, bands) for c in val_cities]
    mean, std = oscd.band_stats(fit)
    if args.model == "ssl4eo":  # keep the pretraining input scale (reflectance / 10000)
        mean, std = np.zeros_like(mean), np.ones_like(std)
    norm = lambda d: (oscd.standardise(d[0], mean, std).astype(np.float32),
                      oscd.standardise(d[1], mean, std).astype(np.float32), d[2])
    fit, val = [norm(d) for d in fit], [norm(d) for d in val]

    pos_frac = np.mean([d[2].mean() for d in fit])
    pos_weight = torch.tensor([min((1 - pos_frac) / max(pos_frac, 1e-4), 20.0)], device=device)

    model = models.build(args.model, len(bands), args.pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    sampler = oscd.PatchSampler(fit, patch=args.patch, seed=args.seed)

    json.dump({**vars(args), "fit_cities": fit_cities, "val_cities": val_cities,
               "test_cities": test_cities, "bands_used": bands,
               "mean": mean.tolist(), "std": std.tolist()},
              open(os.path.join(args.out, "config.json"), "w"), indent=2)

    best_ap, log = -1.0, open(os.path.join(args.out, "log.csv"), "w")
    log.write("epoch,loss,val_ap,seconds\n")
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for _ in range(args.iters):
            batch = [sampler.sample() for _ in range(args.batch)]
            a = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
            b_ = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
            y = torch.from_numpy(np.stack([b[2] for b in batch])[:, None].astype(np.float32)).to(device)
            loss = dice_bce(model(a, b_), y, pos_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        sched.step()
        with torch.no_grad():
            s = np.concatenate([predict_scene(model, d[0], d[1], device).ravel() for d in val])
        t = np.concatenate([d[2].ravel() for d in val])
        ap_val = average_precision(s, t)
        log.write(f"{epoch},{total / args.iters:.4f},{ap_val:.4f},{time.time() - t0:.1f}\n"); log.flush()
        print(f"epoch {epoch}: loss {total / args.iters:.4f}  val AP {ap_val:.4f}  ({time.time() - t0:.0f} s)")
        if ap_val > best_ap:
            best_ap = ap_val
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location=device))
    for c in test_cities:
        x1, x2, y = norm(oscd.load_city(args.images, args.test_labels, c, bands))
        with torch.no_grad():
            p = predict_scene(model, x1, x2, device)
        np.savez_compressed(os.path.join(args.out, "preds", f"{c}.npz"), scores=p, labels=y)
        print(f"saved {c}: AP {average_precision(p.ravel(), y.ravel()):.4f}")
    print(f"best val AP {best_ap:.4f}")


if __name__ == "__main__":
    main()
