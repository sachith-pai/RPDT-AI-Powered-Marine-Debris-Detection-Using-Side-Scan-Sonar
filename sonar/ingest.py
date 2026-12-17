"""Load sonar logs into a Survey.

XTF loading is the fragile part: it is written against pyxtf's documented API but has
only been exercised on synthetic data here, not on real vendor files.
"""
from __future__ import annotations
import math
import os
import numpy as np
import cv2
from .survey import Survey

M_PER_DEG_LAT = 111_320.0


def _haversine_spacing(lat, lon):
    lat = np.radians(np.asarray(lat, float)); lon = np.radians(np.asarray(lon, float))
    dlat = np.diff(lat); dlon = np.diff(lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
    d = 2 * 6_371_000.0 * np.arcsin(np.sqrt(a))
    d = d[d > 1e-3]
    return float(np.median(d)) if len(d) else None


def synth_nav(n, lat0, lon0, heading_deg, spacing_m):
    h = math.radians(heading_deg)
    i = np.arange(n) * spacing_m
    lat = lat0 + i * math.cos(h) / M_PER_DEG_LAT
    lon = lon0 + i * math.sin(h) / (M_PER_DEG_LAT * math.cos(math.radians(lat0)))
    return lat, lon, np.full(n, heading_deg, float)


def load(path, *, range_m=None, spacing_m=None, lat0=None, lon0=None, heading=0.0) -> Survey:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xtf":
        return _load_xtf(path, range_m, spacing_m)
    if ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        return _load_image(path, range_m, spacing_m, lat0, lon0, heading)
    raise ValueError(f"Unsupported file type '{ext}'. Use .xtf or an image (.png/.jpg).")


def _load_image(path, range_m, spacing_m, lat0, lon0, heading) -> Survey:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not read image.")
    raw = img.astype(np.float32) / 255.0
    n, w = raw.shape
    notes = ["Image input: assumed already in ground range with nadir at the image centre."]
    if range_m is None:
        range_m = 50.0; notes.append("range_m not given, assumed 50 m per side.")
    if spacing_m is None:
        spacing_m = 0.2; notes.append("ping spacing not given, assumed 0.2 m.")
    lat = lon = hd = None
    if lat0 is not None and lon0 is not None:
        lat, lon, hd = synth_nav(n, lat0, lon0, heading, spacing_m)
        notes.append("Navigation synthesised from the start lat/lon + heading you gave (straight line).")
    else:
        notes.append("No lat/lon given: positions are reported in pixels/metres only.")
    return Survey(raw, range_m, np.zeros(n, np.float32), spacing_m, lat, lon, hd,
                  ground_corrected=True, source=os.path.basename(path), notes=notes)


def _load_xtf(path, range_m, spacing_m) -> Survey:
    try:
        import pyxtf
    except ImportError as e:
        raise RuntimeError("pyxtf is not installed (pip install pyxtf).") from e
    fh, packets = pyxtf.xtf_read(path)
    pings = packets.get(pyxtf.XTFHeaderType.sonar, [])
    if not pings:
        raise ValueError("No sonar ping packets found in XTF.")
    notes = []
    rows, lat, lon, hd, alt = [], [], [], [], []
    width = None
    for p in pings:
        if len(p.data) < 2:
            continue
        port = np.asarray(p.data[0], np.float32); stbd = np.asarray(p.data[1], np.float32)
        s = min(len(port), len(stbd))
        width = s if width is None else min(width, s)
        rows.append((port, stbd))
        lat.append(getattr(p, "SensorYcoordinate", 0.0) or getattr(p, "ShipYcoordinate", 0.0))
        lon.append(getattr(p, "SensorXcoordinate", 0.0) or getattr(p, "ShipXcoordinate", 0.0))
        hd.append(getattr(p, "SensorHeading", 0.0) or getattr(p, "ShipHeading", 0.0))
        alt.append(getattr(p, "SensorPrimaryAltitude", 0.0) or 0.0)
    raw = np.stack([np.concatenate([a[:width][::-1], b[:width]]) for a, b in rows]).astype(np.float32)
    # port channel is stored near->far, so reverse it to get far->near on the left.
    lat = np.asarray(lat, float); lon = np.asarray(lon, float); hd = np.asarray(hd, float)
    alt = np.asarray(alt, np.float32)
    if range_m is None:
        try:
            range_m = float(pings[0].ping_chan_headers[0].SlantRange) or None
        except Exception:
            range_m = None
        if range_m is None:
            range_m = 50.0; notes.append("Slant range not in headers, assumed 50 m per side.")
    if np.all(alt == 0):
        notes.append("No altitude in ping headers: ground-range correction uses altitude 0 (wrong if towfish is off the seabed).")
    nav_ok = np.all(np.abs(lat) <= 90) and np.all(np.abs(lon) <= 180) and np.any(lat != 0)
    if not nav_ok:
        notes.append("Coordinates are zero or not in degrees (XTF CoordinateUnits not handled): geotagging disabled.")
        lat = lon = hd = None
    if spacing_m is None:
        spacing_m = _haversine_spacing(lat, lon) if nav_ok else None
        if spacing_m is None:
            spacing_m = 0.2; notes.append("Ping spacing unknown, assumed 0.2 m.")
    notes.append("Layback not applied: lat/lon are the towfish/ship position as logged, not the corrected fish position.")
    return Survey(raw, range_m, alt, spacing_m, lat, lon, hd, False, os.path.basename(path), notes)
