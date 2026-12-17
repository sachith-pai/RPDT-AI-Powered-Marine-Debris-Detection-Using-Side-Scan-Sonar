# Sixth Sense: marine debris detection with side-scan sonar

**P110 · Rapid Prototyping for Engineering · Early prototype**

Discarded fishing gear, especially ghost nets, can stay underwater for a long time, harming marine life and endangering navigation. Finding it by reviewing sonar imagery by hand is slow. This project explores a tool that flags likely debris, estimates where it is, and hands the result to a person to check.

![Web app showing detection boxes on a sonar image and a detection report](docs/images/web-app.jpg)

*The prototype running the classical detector on a third-party sonar screenshot (see [credits](docs/images/CREDITS.md)).*

**Reading this result:** it shows the workflow, not reliable accuracy. The large box around the wreck is labelled "Ghost net", and several boxes fall on screen text, the image edges or the edge of the water column. Sizes assume a 50 m range per side, while the source screenshot shows 130 m, so they are not correct. No start position was given, so latitude and longitude are blank.

## How it works

```mermaid
flowchart LR
    A[Sonar log<br>XTF / PNG / JPG] --> B[Preprocess]
    B --> C[Detect]
    C --> D[Score]
    D --> E[Geotag]
    E --> F[Waterfall overlay]
    F --> G[CSV / JSON report]
```

1. **Preprocess:** slant-to-ground range correction, dropout masking and beam-pattern normalisation.
2. **Detect:** a classical image-processing baseline, with a slot for trained YOLO weights.
3. **Geotag:** ping position plus across-track offset gives an approximate latitude and longitude.
4. **Review:** detections are drawn on the waterfall and can be downloaded.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest tests                       # sanity check on synthetic data
uvicorn server.main:app --reload   # open http://127.0.0.1:8000
```

Click **Use synthetic demo** first. Then try your own `.xtf` file or a PNG/JPG waterfall. For images, fill in range, spacing, start position and heading under **Image / metadata options**.

### Optional: trained YOLO model

```bash
pip install ultralytics
export P110_WEIGHTS=/path/to/best.pt   # Windows: set P110_WEIGHTS=C:\path\to\best.pt
uvicorn server.main:app --reload
```

Class names come from the model. Shadow scoring from the classical detector is not yet applied to YOLO output. Ultralytics is licensed under AGPL-3.0.

## Project layout

```
sonar/ingest.py      XTF (pyxtf) and image loading
sonar/preprocess.py  range correction, dropout mask, normalisation
sonar/detect.py      ClassicalDetector and YoloDetector
sonar/survey.py      Survey data structure
sonar/pipeline.py    preprocess, detect and report in one call
sonar/geo.py                 pixel to latitude/longitude
sonar/report.py      CSV / JSON export
sonar/synth.py       synthetic survey line for testing
server/main.py       FastAPI: /api/analyze, /api/report/{job}.csv|json
static/index.html    web UI
tests/               checks on synthetic data
docs/                project report and example images
```

## Current status and limitations

| Area | Status |
|---|---|
| Range correction, dropout masking, detection, georeferencing, reports, API, UI | Tested on synthetic data only |
| XTF reader | Not tested on real data; only coordinates in degrees are handled |
| Classification | Baseline cannot reliably tell man-made from natural objects; class labels are geometric guesses (the synthetic net is labelled "Other debris") |
| Confidence scores | Not calibrated, so do not read them as probabilities |
| Position | No layback, roll/pitch or slope correction; expect tens of metres of error on towed systems |
| Processing | Whole file at once, not real-time |

## Concept vs. prototype

The [project report](docs/project-report.pdf) describes the original proposal, written before a prototype was supplied. The current design differs:

| Proposed | Prototype |
|---|---|
| Streamlit dashboard | FastAPI with an HTML page |
| YOLOv8 detection | Classical baseline, YOLO optional |
| U-Net segmentation | Not implemented |
| Human accept/reject step | Not implemented |

## Roadmap

- [ ] Collect and label side-scan sonar data, split by survey to avoid leakage
- [ ] Train YOLO segmentation and report precision, recall and mAP per class
- [ ] Apply shadow, contrast and texture scoring to YOLO detections, then calibrate
- [ ] Add human verification to the UI
- [ ] Stream results tile by tile and merge duplicates across survey lines
- [ ] Measure speed and memory on edge hardware

## Team Sixth Sense

Sachith Pai · Sahana Anand Talikoti · Sidharth A · Rochan Skanda C · Rishith K S · Prakruthi Prasad
