from __future__ import annotations
import numpy as np
import cv2
from .survey import Survey


def ground_range_correct(sv: Survey) -> np.ndarray:
    """Slant -> ground range per ping (flat-seabed assumption), same column count/resolution."""
    n, w = sv.raw.shape
    s = w // 2
    res = sv.range_m / s
    gr = (np.arange(s) + 0.5) * res
    out = np.zeros_like(sv.raw)
    xs = np.arange(s)
    for i in range(n):
        sr = np.sqrt(gr ** 2 + float(sv.altitude_m[i]) ** 2)
        idx = sr / res - 0.5
        port_near_first = sv.raw[i, :s][::-1]
        stbd = sv.raw[i, s:]
        p = np.interp(idx, xs, port_near_first, right=0.0)
        q = np.interp(idx, xs, stbd, right=0.0)
        out[i, :s] = p[::-1]
        out[i, s:] = q
    return out


def preprocess(sv: Survey):
    """Returns (img, dropout_rows, res_m). img has background ~1 after beam-pattern normalisation."""
    img = sv.raw if sv.ground_corrected else ground_range_correct(sv)
    img = img.astype(np.float32)
    n, w = img.shape
    res = sv.range_m / (w // 2)
    row_mean = img.mean(axis=1)
    ref = np.median(row_mean[row_mean > 0]) if np.any(row_mean > 0) else 1.0
    dropout = row_mean < 0.15 * ref          # lost pings / heave dropouts
    good = img[~dropout]
    col_med = np.median(good, axis=0) if len(good) else np.ones(w, np.float32)
    # beam pattern varies smoothly across track: smooth so long linear targets (pipes) don't bias single columns
    col_med = cv2.blur(col_med.astype(np.float32).reshape(1, -1), (31, 1), borderType=cv2.BORDER_REPLICATE).ravel()
    col_med = np.maximum(col_med, 1e-3)
    img = img / col_med[None, :]             # crude beam-pattern / TVG removal
    img[dropout] = 1.0
    img[:, col_med <= 1e-3] = 1.0
    return np.clip(img, 0, 20).astype(np.float32), dropout, res
