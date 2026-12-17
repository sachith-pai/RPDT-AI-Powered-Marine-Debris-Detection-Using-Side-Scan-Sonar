from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class Survey:
    """One side-scan line as a waterfall: rows = pings, cols = port | starboard."""
    raw: np.ndarray                      # (N, 2S) float32, port (far->near) then starboard (near->far)
    range_m: float                       # max range per side (slant range), metres
    altitude_m: np.ndarray               # (N,) towfish altitude per ping, metres
    ping_spacing_m: float                # along-track spacing between pings, metres
    lat: Optional[np.ndarray] = None     # (N,) degrees, None if no navigation
    lon: Optional[np.ndarray] = None
    heading_deg: Optional[np.ndarray] = None
    ground_corrected: bool = False       # True if raw is already in ground range
    source: str = ""
    notes: list = field(default_factory=list)   # assumptions made during ingest (shown in UI)

    @property
    def has_nav(self) -> bool:
        return self.lat is not None and self.lon is not None
