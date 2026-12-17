"""Synthetic side-scan waterfall (slant range) with known objects + natural distractors.
Only for demoing/testing the pipeline: real sonar is far messier."""
from __future__ import annotations
import numpy as np
from .survey import Survey
from .ingest import synth_nav


def make_synthetic(seed=0, n=1200, S=400, range_m=50.0, alt_m=8.0, spacing_m=0.2,
                   lat0=9.9300, lon0=76.2600, heading=90.0):
    rng = np.random.default_rng(seed)
    res = range_m / S
    W = 2 * S
    r = np.concatenate([(S - np.arange(S) - 0.5) * res, (np.arange(S) + 0.5) * res])  # slant range per column
    base = np.where(r > alt_m, 0.25 + 0.75 * np.exp(-(r - alt_m) / 12.0), 0.02)
    ii, jj = np.mgrid[0:n, 0:W]
    ripple = 1 + 0.06 * np.sin(2 * np.pi * (jj * 0.021 + ii * 0.013 + 0.5 * np.sin(ii * 0.01)))
    img = base[None, :] * ripple * rng.exponential(1.0, (n, W))
    truth = []

    def obj(i0, i1, j0, j1, bright, shadow_len, depth, side, kind, fill=1.0):
        reg = np.s_[i0:i1, j0:j1]
        m = rng.random((i1 - i0, j1 - j0)) < fill
        img[reg] = np.where(m, base[j0:j1][None, :] * bright * rng.exponential(1.0, (i1 - i0, j1 - j0)) * 1.0 + 0.0, img[reg])
        if shadow_len:
            if side == "stbd":
                img[i0:i1, j1:j1 + shadow_len] *= (1 - depth)
            else:
                img[i0:i1, j0 - shadow_len:j0] *= (1 - depth)
        truth.append(dict(cls=kind, row=(i0 + i1) / 2, col=(j0 + j1) / 2))

    obj(300, 370, S + 180, S + 228, 5.0, 60, 0.85, "stbd", "Shipwreck")          # ~14 m x 6 m wreck
    obj(500, 800, S + 120, S + 126, 4.0, 8, 0.7, "stbd", "Pipe / cylinder")        # ~60 m x 0.75 m pipe
    obj(850, 900, S - 260, S - 215, 3.5, 0, 0.0, "port", "Ghost net", fill=0.45)   # sparse irregular net, no shadow
    # natural distractors: smooth rocks with short shadows
    for (ri, cj, rr, side) in [(150, S + 90, 9, "stbd"), (650, S - 140, 11, "port"), (1050, S + 250, 8, "stbd"), (420, S - 300, 10, "port")]:
        yy, xx = np.ogrid[:n, :W]
        blob = ((yy - ri) ** 2 / rr ** 2 + (xx - cj) ** 2 / (rr * 0.8) ** 2) < 1
        img[blob] *= 2.2
        s = int(rr * 1.2)
        if side == "stbd":
            img[ri - rr:ri + rr, cj + int(rr * .8):cj + int(rr * .8) + s] *= 0.55
        else:
            img[ri - rr:ri + rr, cj - int(rr * .8) - s:cj - int(rr * .8)] *= 0.55
    for a, b in [(600, 605), (1000, 1003)]:   # lost pings
        img[a:b] = 0.0
    lat, lon, hd = synth_nav(n, lat0, lon0, heading, spacing_m)
    sv = Survey(img.astype(np.float32), range_m, np.full(n, alt_m, np.float32), spacing_m, lat, lon, hd,
                False, "synthetic", ["Synthetic demo data (generated), not a real survey."])
    return sv, truth
