"""FastAPI app: upload a sonar log (or use the synthetic demo), get detections + report.

Run:  uvicorn server.main:app --reload     then open http://127.0.0.1:8000
"""
from __future__ import annotations
import base64, os, tempfile, uuid
from collections import OrderedDict
from typing import Optional
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from sonar import ingest
from sonar.pipeline import analyze, get_detector
from sonar.report import to_csv, to_json
from sonar.synth import make_synthetic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = FastAPI(title="P110 Sonar Debris Detection")
app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "static")), name="static")
JOBS: "OrderedDict[str, dict]" = OrderedDict()


def _png_data_url(img: np.ndarray) -> str:
    vis = (np.clip(img / 4.0, 0, 1) ** 0.7 * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", vis)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "static", "index.html"))


@app.post("/api/analyze")
async def api_analyze(
    file: Optional[UploadFile] = File(None),
    demo: bool = Form(False),
    range_m: Optional[float] = Form(None),
    spacing_m: Optional[float] = Form(None),
    lat0: Optional[float] = Form(None),
    lon0: Optional[float] = Form(None),
    heading: float = Form(0.0),
):
    try:
        if demo or file is None:
            sv, _ = make_synthetic()
        else:
            suffix = os.path.splitext(file.filename or "")[1] or ".bin"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(await file.read()); path = tmp.name
            try:
                sv = ingest.load(path, range_m=range_m, spacing_m=spacing_m, lat0=lat0, lon0=lon0, heading=heading)
                sv.source = file.filename or sv.source
            finally:
                os.unlink(path)
        res = analyze(sv, get_detector())
    except (ValueError, RuntimeError) as e:
        raise HTTPException(400, str(e))
    job = uuid.uuid4().hex[:10]
    meta = dict(source=sv.source, detector=res["detector"], range_m=sv.range_m,
                ping_spacing_m=sv.ping_spacing_m, res_m_per_px=round(res["res_m"], 4),
                georeferenced=sv.has_nav, notes=sv.notes)
    JOBS[job] = dict(rows=res["detections"], meta=meta)
    while len(JOBS) > 20:
        JOBS.popitem(last=False)
    h, w = res["img"].shape
    return dict(job=job, width=w, height=h, image=_png_data_url(res["img"]),
                detections=res["detections"], meta=meta)


@app.get("/api/report/{job}.{fmt}")
def report(job: str, fmt: str, min_conf: float = 0.0):
    j = JOBS.get(job)
    if not j:
        raise HTTPException(404, "Unknown job (server restarted?). Re-run the analysis.")
    rows = [r for r in j["rows"] if r["confidence_pct"] >= min_conf]
    if fmt == "csv":
        return Response(to_csv(rows), media_type="text/csv",
                        headers={"Content-Disposition": f"attachment; filename=anomalies_{job}.csv"})
    if fmt == "json":
        return Response(to_json(rows, j["meta"]), media_type="application/json",
                        headers={"Content-Disposition": f"attachment; filename=anomalies_{job}.json"})
    raise HTTPException(400, "fmt must be csv or json")
