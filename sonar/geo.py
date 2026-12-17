from __future__ import annotations
import math
import numpy as np
from .survey import Survey

M_PER_DEG_LAT = 111_320.0


def pixel_to_latlon(sv: Survey, row: float, col: float, width: int, res_m: float):
    """Position of an image pixel: ping position + across-track offset perpendicular to heading."""
    if not sv.has_nav:
        return None, None
    i = int(np.clip(round(row), 0, len(sv.lat) - 1))
    across = (col - width / 2) * res_m                  # + = starboard
    h = float(sv.heading_deg[i]) if sv.heading_deg is not None else 0.0
    ang = math.radians(h + (90 if across >= 0 else -90))
    d = abs(across)
    lat = sv.lat[i] + d * math.cos(ang) / M_PER_DEG_LAT
    lon = sv.lon[i] + d * math.sin(ang) / (M_PER_DEG_LAT * math.cos(math.radians(sv.lat[i])))
    return float(lat), float(lon)
