from __future__ import annotations
import os
import numpy as np
from .preprocess import preprocess
from .detect import ClassicalDetector, YoloDetector
from .report import build_report


def get_detector(name=None):
    weights = os.environ.get("P110_WEIGHTS")
    if (name == "yolo" or (name is None and weights)):
        if not weights:
            raise RuntimeError("Set P110_WEIGHTS to a YOLO .pt file to use the yolo detector.")
        return YoloDetector(weights)
    return ClassicalDetector()


def analyze(sv, detector=None):
    detector = detector or get_detector()
    img, dropout, res = preprocess(sv)
    dets = detector.detect(img, dropout, res, sv.ping_spacing_m)
    rows = build_report(sv, dets, img.shape[1], res)
    return dict(img=img, dropout=dropout, res_m=res, detections=rows, detector=detector.name)
