"""
EduSense AI — central configuration.
All scoring weights, thresholds, and zone definitions live here so they can be
tuned without touching pipeline logic.
"""

# ---------------------------------------------------------------------------
# Per-student Attention Score (rule-based, sums to 100)
# ---------------------------------------------------------------------------
ATTENTION_SCORE_WEIGHTS = {
    "looking_front": 50,   # head yaw/pitch within "facing forward" tolerance
    "face_detected": 20,   # a face mesh was found at all for this student
    "head_upright": 20,    # roll close to 0 (not tilted/slumped)
    "eyes_visible": 10,    # eye landmarks visible / not occluded
}

ATTENTION_CLASS_THRESHOLDS = {
    "highly_attentive": 90,   # 90-100
    "attentive": 70,          # 70-89
    # below 70 -> distracted
}

# Head-pose angle tolerances (degrees) for "looking front"
YAW_FRONT_TOLERANCE = 20      # left/right
PITCH_FRONT_TOLERANCE = 20    # up/down (some down-tolerance added separately for note-taking)
PITCH_DOWN_NOTE_TAKING_ALLOWANCE = 15  # extra allowance since students write in notebooks
ROLL_UPRIGHT_TOLERANCE = 15

# ---------------------------------------------------------------------------
# Classroom Engagement Index (CEI) component weights (must sum to 100)
# ---------------------------------------------------------------------------
CEI_WEIGHTS = {
    "attention": 0.35,
    "face_visibility": 0.25,
    "head_orientation": 0.25,
    "participation_factor": 0.15,
}

# Participation factor is a proxy since we can't measure hand-raises/speech
# from a single still image. Default assumes moderate participation unless
# overridden by the caller (e.g. teacher manually logs a participation count).
DEFAULT_PARTICIPATION_FACTOR = 70  # out of 100

# ---------------------------------------------------------------------------
# Heatmap zone colors (RGB)
# ---------------------------------------------------------------------------
ZONE_COLORS = {
    "high": (34, 197, 94),     # green
    "medium": (234, 179, 8),   # yellow
    "low": (239, 68, 68),      # red
}
ZONE_THRESHOLDS = {
    "high": 80,     # score >= 80
    "medium": 60,   # 60 <= score < 80
    # below 60 -> low
}

# ---------------------------------------------------------------------------
# Seating rows — students are bucketed into thirds of image height (by bbox
# center y). This is a simple heuristic; swap for calibrated desk-row
# coordinates if the camera angle is fixed per classroom.
# ---------------------------------------------------------------------------
ROW_LABELS = ["Front", "Middle", "Back"]
COLUMN_LABELS = ["Left", "Center", "Right"]

# Risk-cluster detection: minimum number of adjacent low-attention students
# in the same row+column zone to flag as a "high risk zone"
RISK_CLUSTER_MIN_STUDENTS = 3
RISK_ZONE_SCORE_THRESHOLD = 60

# ---------------------------------------------------------------------------
# Detection thresholds
# ---------------------------------------------------------------------------
YOLO_MODEL = "yolov8n.pt"          # nano model: fastest, good enough for person detection
YOLO_PERSON_CLASS_ID = 0            # COCO class 0 = person
YOLO_CONFIDENCE_THRESHOLD = 0.35

FACE_MESH_MAX_FACES = 80
FACE_MESH_MIN_DETECTION_CONFIDENCE = 0.4
