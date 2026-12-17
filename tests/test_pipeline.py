import numpy as np
from sonar.synth import make_synthetic
from sonar.pipeline import analyze
from sonar.geo import pixel_to_latlon


def _hit(rows, cls, row, tol_rows=80):
    return [r for r in rows if r["class"] == cls and r["ping_start"] - tol_rows <= row <= r["ping_end"] + tol_rows]


def test_synthetic_wreck_and_pipe_found():
    sv, truth = make_synthetic()
    res = analyze(sv)
    rows = res["detections"]
    assert _hit(rows, "Shipwreck", truth[0]["row"]), "wreck missed"
    assert _hit(rows, "Pipe / cylinder", truth[1]["row"]), "pipe missed"
    # net: classical baseline can't label it reliably, but something must be flagged there
    assert [r for r in rows if r["ping_start"] - 20 <= truth[2]["row"] <= r["ping_end"] + 20]


def test_dropout_pings_do_not_create_detections():
    sv, _ = make_synthetic()
    rows = analyze(sv)["detections"]
    for r in rows:
        assert not (r["ping_start"] >= 600 and r["ping_end"] <= 605 and r["ping_end"] - r["ping_start"] < 6)


def test_georef_side_and_offset():
    sv, _ = make_synthetic(heading=90.0)       # heading east -> starboard is south
    w = sv.raw.shape[1]
    lat_s, lon_s = pixel_to_latlon(sv, 100, w / 2 + 80, w, 0.125)    # 10 m starboard
    lat_p, _ = pixel_to_latlon(sv, 100, w / 2 - 80, w, 0.125)        # 10 m port
    assert lat_s < sv.lat[100] < lat_p
    assert abs((sv.lat[100] - lat_s) * 111320 - 10) < 0.2


def test_report_fields():
    sv, _ = make_synthetic()
    r = analyze(sv)["detections"][0]
    for k in ["id", "class", "confidence_pct", "lat", "lon", "length_m", "width_m"]:
        assert k in r
    assert 0 <= r["confidence_pct"] <= 100
