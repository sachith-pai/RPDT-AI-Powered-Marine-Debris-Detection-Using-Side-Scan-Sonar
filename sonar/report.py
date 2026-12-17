from __future__ import annotations
import csv, io, json
from .geo import pixel_to_latlon

FIELDS = ["id", "class", "confidence_pct", "lat", "lon", "length_m", "width_m",
          "ping_start", "ping_end", "side", "flags"]


def build_report(sv, dets, width, res_m):
    rows = []
    for k, d in enumerate(dets, 1):
        lat, lon = pixel_to_latlon(sv, (d.row0 + d.row1) / 2, (d.col0 + d.col1) / 2, width, res_m)
        f = d.features
        rows.append({
            "id": k, "class": d.cls, "confidence_pct": round(d.conf * 100, 1),
            "lat": None if lat is None else round(lat, 6), "lon": None if lon is None else round(lon, 6),
            "length_m": round(f.get("length_m", 0), 1), "width_m": round(f.get("width_m", 0), 1),
            "ping_start": d.row0, "ping_end": d.row1, "side": f.get("side", ""),
            "flags": "; ".join(d.flags),
            "bbox_px": [d.col0, d.row0, d.col1 - d.col0, d.row1 - d.row0],
        })
    return rows


def to_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
    return buf.getvalue()


def to_json(rows, meta=None):
    return json.dumps({"meta": meta or {}, "detections": rows}, indent=2)
