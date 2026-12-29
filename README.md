# EduSense AI — Intelligent Classroom Image Analytics

Rule-based, explainable classroom engagement analytics from a single classroom photo:
student/face detection, head-pose-based attention scoring, a Classroom Engagement
Index (CEI), a visual heatmap, seating-row analytics, AI-generated teacher
recommendations, and a downloadable PDF report.

## ⚠️ Before you use this on real students

This tool analyzes faces and estimated attention of real people, most likely minors.
Before deploying it in a real classroom:

- **Get consent** from the school/parents per your jurisdiction's rules for
  processing images/biometric data of children (e.g. FERPA/COPPA in the US, GDPR-K
  in the EU, DPDP Act in India).
- **Treat the "Attention Score" as a proxy, not a fact.** It's derived from head
  orientation and face visibility — it cannot see what a student is actually
  thinking. A student looking at the teacher may be zoned out; one looking down may
  be taking notes (the scoring gives partial credit for this, but it's still a
  guess). Don't use individual scores for grading, discipline, or formal records.
  Aggregate, classroom-level trends are far more defensible than
  per-student labels.
- **Minimize retention.** Consider discarding raw uploaded images after generating
  the aggregate report, and avoid storing anything that identifies individual
  students long-term.

## Architecture

```
Classroom Image
      │
      ▼
Image Preprocessing (OpenCV)
      │
      ▼
Student Detection (YOLOv8 — person class)
      │
      ▼
Per-student crop → Face Detection + Landmarks (MediaPipe Face Mesh)
      │
      ▼
Head Pose Estimation (OpenCV solvePnP, 6-point model)
      │
      ▼
Rule-based Attention Score (0-100, explainable breakdown)
      │
      ▼
Classroom Analytics Engine (CEI, seating rows, risk-zone clustering)
      │
      ▼
Dashboard (Streamlit + Plotly) + PDF Report (ReportLab)
```

## Project structure

```
edusense/
├── app.py                   # Streamlit entry point
├── requirements.txt
├── modules/
│   ├── config.py             # All weights/thresholds — tune here, not in logic
│   ├── detection.py          # YOLOv8 student/person detection
│   ├── face_analysis.py      # MediaPipe Face Mesh + head pose + attention score
│   ├── seating.py            # Row/column zone assignment
│   ├── scoring.py            # CEI, row engagement, risk-zone clustering
│   ├── heatmap.py            # Annotated image + heatmap overlay (OpenCV)
│   ├── charts.py             # Plotly pie / bar / gauge charts
│   ├── recommendations.py    # Rule-based teacher suggestions
│   └── report.py             # PDF report builder (ReportLab)
└── assets/
    └── sample_classroom.png  # Your uploaded sample image
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

First run will auto-download the YOLOv8 nano weights (`yolov8n.pt`, ~6MB) —
requires internet once, then it's cached locally.

## Run

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`),
upload a classroom photo, and explore the tabs.

## How the scoring works (all in `modules/config.py`)

**Attention Score per student (0–100):**
| Condition | Points |
|---|---|
| Looking front | +50 (partial +25 if looking down — note-taking allowance) |
| Face detected | +20 |
| Head upright (low roll) | +20 |
| Eyes visible | +10 |

`90–100` → Highly Attentive · `70–89` → Attentive · `<70` → Distracted

**Classroom Engagement Index (CEI):**
`Attention×35% + Face Visibility×25% + Head Orientation×25% + Participation×15%`

Participation can't be measured from a still photo, so it's a manual slider input
in the sidebar — defaults to 70. Wire it up to real data (e.g. a clicker-response
count, or teacher-logged hand-raises) for something more meaningful.

**Risk zones:** the image is split into a 3×3 grid (Front/Middle/Back ×
Left/Center/Right). A zone is flagged if **3+ students** in it score below 60 —
this surfaces clusters ("Back-right corner: 6 students low attention") instead of
listing individuals, which is both more actionable and more privacy-respecting.

## Notes / known limitations

- **Seating row/column detection is a position heuristic** (thirds of the image),
  not calibrated to real desks. For a fixed classroom camera, replace
  `modules/seating.py` with actual desk-grid coordinates for much better accuracy.
- **YOLOv8n** is tuned for speed over accuracy on small/occluded students (e.g. kids
  hidden behind others). Swap `YOLO_MODEL` in `config.py` to `yolov8s.pt` or
  `yolov8m.pt` for better recall at the cost of speed.
- **MediaPipe's legacy `solutions` API** (`mediapipe.solutions.face_mesh`) is what
  this code uses — it ships in the standard `pip install mediapipe` wheel. If your
  environment only has the newer Tasks API (`mediapipe.tasks`), you'll need to
  download a `.task` model file and adapt `face_analysis.py` accordingly — see
  MediaPipe's Face Landmarker docs.
- This is a **rule-based, explainable system by design** — no model training
  required, matching the original spec — but that also means it will be less
  accurate than a trained attention-classification model in noisy real-world
  photos (poor lighting, extreme angles, occlusion).
