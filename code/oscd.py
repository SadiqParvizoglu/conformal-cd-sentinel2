"""OSCD (Onera Satellite Change Detection) loader.

Expected layout, as distributed on IEEE DataPort / rcdaudt.github.io/oscd:

    <images>/train.txt, <images>/test.txt         comma-separated city names
    <images>/<city>/imgs_1_rect/B01.tif ... B12.tif, B8A.tif
    <images>/<city>/imgs_2_rect/...
    <labels>/<city>/cm/cm.png                     (train and test label folders)

Reflectance is divided by 10000, clipped to [0, 1], then standardised per band
with statistics from the training cities.
"""
from __future__ import annotations

import os

import numpy as np
import tifffile

BANDS_ALL = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A",
             "B09", "B10", "B11", "B12"]
BANDS_10M = ["B02", "B03", "B04", "B08"]


def read_city_list(images_dir: str, split: str) -> list[str]:
    with open(os.path.join(images_dir, f"{split}.txt")) as f:
        return [c.strip() for c in f.read().replace("\n", ",").split(",") if c.strip()]


def cities_with_labels(images_dir: str, labels_dir: str) -> list[str]:
    """Cities that have both images and a change map in labels_dir (sorted)."""
    out = []
    for c in sorted(os.listdir(labels_dir)):
        if os.path.isdir(os.path.join(labels_dir, c, "cm")) and os.path.isdir(os.path.join(images_dir, c)):
            out.append(c)
    return out


def read_image(images_dir: str, city: str, date: int, bands) -> np.ndarray:
    folder = os.path.join(images_dir, city, f"imgs_{date}_rect")
    arrs = [tifffile.imread(os.path.join(folder, f"{b}.tif")).astype(np.float32) for b in bands]
    h = min(a.shape[0] for a in arrs)
    w = min(a.shape[1] for a in arrs)
    x = np.stack([a[:h, :w] for a in arrs])
    return np.clip(x / 10000.0, 0.0, 1.0)


def read_label(labels_dir: str, city: str) -> np.ndarray:
    folder = os.path.join(labels_dir, city, "cm")
    png = os.path.join(folder, "cm.png")
    if os.path.exists(png):
        import imageio.v3 as iio
        y = iio.imread(png)
        if y.ndim == 3:
            y = y[..., 0]
        return (y > 0).astype(np.uint8)
    tif = os.path.join(folder, f"{city}-cm.tif")
    y = tifffile.imread(tif)
    return (y > 1 if y.max() == 2 else y > 0).astype(np.uint8)


def load_city(images_dir, labels_dir, city, bands):
    x1 = read_image(images_dir, city, 1, bands)
    x2 = read_image(images_dir, city, 2, bands)
    y = read_label(labels_dir, city)
    h = min(x1.shape[1], x2.shape[1], y.shape[0])
    w = min(x1.shape[2], x2.shape[2], y.shape[1])
    return x1[:, :h, :w], x2[:, :h, :w], y[:h, :w]


def band_stats(cities_data) -> tuple[np.ndarray, np.ndarray]:
    xs = np.concatenate([np.concatenate([d[0], d[1]], axis=2).reshape(d[0].shape[0], -1)
                         for d in cities_data], axis=1)
    return xs.mean(axis=1), xs.std(axis=1) + 1e-6


def standardise(x, mean, std):
    return (x - mean[:, None, None]) / std[:, None, None]


class PatchSampler:
    """Random training patches; with probability p_change the patch is centred on a changed pixel."""

    def __init__(self, cities_data, patch=96, p_change=0.5, seed=0):
        self.data = cities_data
        self.patch = patch
        self.p_change = p_change
        self.rng = np.random.default_rng(seed)
        self.changed = [np.argwhere(d[2] > 0) for d in cities_data]

    def sample(self):
        i = self.rng.integers(len(self.data))
        x1, x2, y = self.data[i]
        H, W = y.shape
        p = self.patch
        if self.rng.random() < self.p_change and len(self.changed[i]):
            r, c = self.changed[i][self.rng.integers(len(self.changed[i]))]
            r0 = int(np.clip(r - p // 2, 0, H - p))
            c0 = int(np.clip(c - p // 2, 0, W - p))
        else:
            r0 = int(self.rng.integers(0, H - p + 1))
            c0 = int(self.rng.integers(0, W - p + 1))
        a, b, t = (x1[:, r0:r0 + p, c0:c0 + p], x2[:, r0:r0 + p, c0:c0 + p], y[r0:r0 + p, c0:c0 + p])
        k = int(self.rng.integers(4))
        a, b, t = np.rot90(a, k, (1, 2)), np.rot90(b, k, (1, 2)), np.rot90(t, k)
        if self.rng.random() < 0.5:
            a, b, t = a[:, :, ::-1], b[:, :, ::-1], t[:, ::-1]
        if self.rng.random() < 0.5:  # swap dates: change is symmetric
            a, b = b, a
        return np.ascontiguousarray(a), np.ascontiguousarray(b), np.ascontiguousarray(t)
