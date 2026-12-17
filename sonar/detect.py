"""Detectors.

ClassicalDetector: highlight/shadow baseline. It finds bright blobs against the local background,
checks for an acoustic shadow downrange, and uses crude geometry to label them. It CANNOT reliably
tell man-made from natural (rocks look like wrecks) - that is what a trained model is for.

YoloDetector: wraps an Ultralytics model if you supply weights. Untested here (no trained weights).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import cv2
import numpy as np

CLASSES = ["Shipwreck", "Pipe / cylinder", "Ghost net", "Other debris"]


@dataclass
class Detection:
    row0: int; row1: int; col0: int; col1: int     # pixel bbox, end-exclusive
    cls: str
    conf: float                                     # 0..1
    features: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


class ClassicalDetector:
    name = "classical"

    def __init__(self, z_thr=3.5, min_area_m2=1.5, nadir_skip_m=2.0, min_contrast=1.6):
        self.z_thr = z_thr
        self.min_contrast = min_contrast
        self.min_area_m2 = min_area_m2
        self.nadir_skip_m = nadir_skip_m

    def detect(self, img, dropout, res_m, dy_m):
        n, w = img.shape
        # robust background: median of a downsampled copy (objects smaller than half the window don't bias it)
        q = np.clip(img * 40.0, 0, 255).astype(np.uint8)
        small = cv2.resize(q, (w // 4, n // 4), interpolation=cv2.INTER_AREA)
        bg_small = cv2.medianBlur(small, 51)
        bg = cv2.resize(bg_small, (w, n), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 40.0
        bg = np.maximum(bg, 0.05)
        # multi-scale: isotropic, along-track-elongated (pipes), across-track-elongated; union of hits
        mask = np.zeros(img.shape, bool)
        z = None
        for sx, sy in [(1.5, 1.5), (1.5, 8.0), (6.0, 1.5), (4.0, 4.0)]:
            sm = cv2.GaussianBlur(img, (0, 0), sigmaX=sx, sigmaY=sy)
            d = sm - bg
            sd = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-3
            zi = d / sd
            mask |= zi > self.z_thr
            z = zi if z is None else np.maximum(z, zi)
        c = w // 2
        skip = int(self.nadir_skip_m / res_m)
        mask[:, c - skip:c + skip] = False
        mask[:, : int(0.04 * w)] = False
        mask[:, -int(0.04 * w):] = False
        mask[dropout] = False
        m8 = mask.astype(np.uint8) * 255
        m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        cnt, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
        out = []
        for k in range(1, cnt):
            x, y, bw, bh, area = stats[k]
            area_m2 = area * res_m * dy_m
            if area_m2 < self.min_area_m2:
                continue
            comp = (lab[y:y + bh, x:x + bw] == k).astype(np.uint8)
            sub = comp > 0
            contrast = float(img[y:y + bh, x:x + bw][sub].mean() / bg[y:y + bh, x:x + bw][sub].mean())
            if contrast < self.min_contrast:
                continue
            f = self._features(comp, x, y, bw, bh, area, img, bg, z, res_m, dy_m, c, dropout)
            f['fill'] = float(mask[y:y + bh, x:x + bw].mean())
            f['contrast'] = contrast
            cls = self._classify(f)
            conf = self._score(f, cls)
            flags = []
            if f["dropout_frac"] > 0.2:
                conf *= 0.5; flags.append("overlaps dropout")
            if y == 0 or y + bh >= n:
                flags.append("cut by line start/end")
            out.append(Detection(int(y), int(y + bh), int(x), int(x + bw), cls, float(conf), f, flags))
        out.sort(key=lambda d: -d.conf)
        return out

    @staticmethod
    def _features(comp, x, y, bw, bh, area, img, bg, z, res_m, dy_m, c, dropout):
        pts = cv2.findNonZero(comp)
        pts = pts.reshape(-1, 2)
        mpts = np.stack([pts[:, 0] * res_m, pts[:, 1] * dy_m], 1).astype(np.float32)
        (_, (rw, rh), _) = cv2.minAreaRect(mpts)
        rw, rh = max(rw, 1e-3), max(rh, 1e-3)
        area_m2 = area * res_m * dy_m
        rect = float(min(1.0, area_m2 / (rw * rh)))
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.convexHull(max(cs, key=cv2.contourArea))
        solidity = float(area / max(cv2.contourArea(hull), 1.0))
        # shadow downrange (away from nadir)
        starboard = (x + bw / 2) >= c
        sw = max(bw, 6)
        if starboard:
            c0, c1 = x + bw, min(img.shape[1], x + bw + sw)
        else:
            c0, c1 = max(0, x - sw), x
        if c1 - c0 >= 2:
            reg = img[y:y + bh, c0:c1]; ref = bg[y:y + bh, c0:c1].mean()
            shadow = float(np.clip(1.0 - reg.mean() / max(ref, 1e-3), 0, 1))
        else:
            shadow = 0.0
        zmean = float(z[y:y + bh, x:x + bw][comp > 0].mean())
        return dict(length_m=max(rw, rh), width_m=min(rw, rh), aspect=max(rw, rh) / min(rw, rh),
                    area_m2=area_m2, rect=rect, solidity=solidity, shadow=shadow, z_mean=zmean,
                    side="starboard" if starboard else "port",
                    dropout_frac=float(dropout[y:y + bh].mean()))

    @staticmethod
    def _classify(f):
        if f["aspect"] >= 8 and f["width_m"] <= 3.5 and f["rect"] > 0.6:
            return "Pipe / cylinder"
        if f["length_m"] >= 6 and f["rect"] >= 0.7 and f["shadow"] >= 0.25:
            return "Shipwreck"
        if f["length_m"] >= 3 and f["shadow"] < 0.15 and (f["fill"] < 0.5 or f["solidity"] < 0.6):
            return "Ghost net"
        return "Other debris"

    @staticmethod
    def _score(f, cls):
        s = -1.2 + 0.8 * (f["z_mean"] - 2.5)
        if cls != "Ghost net":          # nets are low-profile: no shadow expected, don't reward/penalise it
            s += 2.5 * f["shadow"]
            s += 2.0 * (f["rect"] - 0.6)
        else:
            s += 1.0 * (0.7 - f["solidity"])
        p = _sigmoid(s)
        if cls == "Other debris":
            p *= 0.7        # heuristics can't separate natural from man-made: never report high confidence here
        return p


class YoloDetector:
    """Tiles the waterfall, runs an Ultralytics model, merges with NMS. UNTESTED (needs your weights)."""
    name = "yolo"

    def __init__(self, weights, tile=640, stride=512, conf=0.05):
        from ultralytics import YOLO   # lazy: heavy import
        self.model = YOLO(weights); self.tile = tile; self.stride = stride; self.conf = conf

    def detect(self, img, dropout, res_m, dy_m):
        n, w = img.shape
        vis = (np.clip(img / 4.0, 0, 1) * 255).astype(np.uint8)
        boxes, scores, cls_ids = [], [], []
        for y0 in range(0, max(1, n - self.tile + self.stride), self.stride):
            y0 = min(y0, max(0, n - self.tile))
            tile = vis[y0:y0 + self.tile]
            tile3 = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
            r = self.model.predict(tile3, conf=self.conf, verbose=False)[0]
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                boxes.append([int(x1), int(y1 + y0), int(x2 - x1), int(y2 - y1)])
                scores.append(float(b.conf[0])); cls_ids.append(int(b.cls[0]))
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, 0.5) if boxes else []
        names = self.model.names
        out = []
        for i in np.array(keep).flatten():
            x, y, bw, bh = boxes[i]
            out.append(Detection(y, y + bh, x, x + bw, str(names[cls_ids[i]]), scores[i],
                                 {"length_m": max(bw * res_m, bh * dy_m), "width_m": min(bw * res_m, bh * dy_m)}))
        out.sort(key=lambda d: -d.conf)
        return out
