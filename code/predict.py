import numpy as np
import torch
import torch.nn.functional as F


def predict_scene(model, x1, x2, device, window=256, overlap=64):
    """Sliding-window probability map for one scene (C, H, W) -> (H, W)."""
    model.eval()
    C, H, W = x1.shape
    out = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    step = window - overlap
    rows = list(range(0, max(H - window, 0) + 1, step)) or [0]
    cols = list(range(0, max(W - window, 0) + 1, step)) or [0]
    if rows[-1] + window < H: rows.append(H - window)
    if cols[-1] + window < W: cols.append(W - window)
    for r in rows:
        for c in cols:
            a = x1[:, r:r + window, c:c + window]
            b = x2[:, r:r + window, c:c + window]
            h, w = a.shape[1:]
            m = getattr(model, "pad_to", 16)
            ph, pw = (-h) % m, (-w) % m
            ta = F.pad(torch.from_numpy(a)[None], (0, pw, 0, ph), mode="reflect").to(device)
            tb = F.pad(torch.from_numpy(b)[None], (0, pw, 0, ph), mode="reflect").to(device)
            p = torch.sigmoid(model(ta, tb))[0, 0, :h, :w].float().cpu().numpy()
            out[r:r + h, c:c + w] += p
            cnt[r:r + h, c:c + w] += 1
    return out / np.maximum(cnt, 1)
