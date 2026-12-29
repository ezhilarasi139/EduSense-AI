"""
Face detection + head pose estimation + rule-based Attention Score.

Uses MediaPipe Face Mesh (468 landmarks) and OpenCV solvePnP for head pose,
exactly as scoped: no model training required.
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import cv2

from . import config

# 6-point 3D face model (generic, in mm) used for solvePnP head pose.
# Landmark indices refer to MediaPipe Face Mesh's 468-point topology.
_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # Nose tip         -> landmark 1
    (0.0, -63.6, -12.5),      # Chin             -> landmark 152
    (-43.3, 32.7, -26.0),     # Left eye corner  -> landmark 33
    (43.3, 32.7, -26.0),      # Right eye corner -> landmark 263
    (-28.9, -28.9, -24.1),    # Left mouth corner-> landmark 61
    (28.9, -28.9, -24.1),     # Right mouth corner->landmark 291
])
_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

# Landmarks used as a cheap "are the eyes visible / open" signal
_LEFT_EYE_IDS = [33, 159, 133, 145]
_RIGHT_EYE_IDS = [263, 386, 362, 374]


@dataclass
class HeadPose:
    yaw: float    # left(-)/right(+) degrees
    pitch: float  # up(-)/down(+) degrees
    roll: float   # tilt degrees


@dataclass
class FaceAnalysisResult:
    student_id: int
    face_detected: bool
    head_pose: Optional[HeadPose] = None
    eyes_visible: bool = False
    looking_direction: str = "unknown"  # front / left / right / down / unknown
    attention_score: int = 0
    attention_class: str = "distracted"
    breakdown: dict = field(default_factory=dict)


class FaceAnalyzer:
    def __init__(self):
        # Imported here so the module stays importable even if mediapipe's
        # `solutions` API isn't present in a given environment (see README
        # for the pinned mediapipe version this expects).
        import mediapipe as mp
        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=config.FACE_MESH_MAX_FACES,
            refine_landmarks=True,
            min_detection_confidence=config.FACE_MESH_MIN_DETECTION_CONFIDENCE,
        )

    def close(self):
        self._face_mesh.close()

    def analyze_crop(self, student_id: int, crop_bgr: np.ndarray) -> FaceAnalysisResult:
        """
        Run face mesh on a single student's cropped region and compute their
        Attention Score. crop_bgr should already be the student's head/upper-
        body crop (see detection.StudentDetector.crop_student).
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return FaceAnalysisResult(student_id=student_id, face_detected=False)

        h, w = crop_bgr.shape[:2]
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return self._score(student_id, face_detected=False)

        # Take the largest/most central face if multiple were picked up in the crop
        landmarks = results.multi_face_landmarks[0].landmark

        pose = self._estimate_head_pose(landmarks, w, h)
        eyes_visible = self._eyes_visible(landmarks)

        return self._score(student_id, face_detected=True, pose=pose, eyes_visible=eyes_visible)

    def _estimate_head_pose(self, landmarks, w: int, h: int) -> Optional[HeadPose]:
        try:
            image_points = np.array([
                (landmarks[i].x * w, landmarks[i].y * h) for i in _LANDMARK_IDS
            ], dtype="double")

            focal_length = w
            center = (w / 2, h / 2)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype="double")
            dist_coeffs = np.zeros((4, 1))

            success, rvec, _ = cv2.solvePnP(
                _MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE
            )
            if not success:
                return None

            rmat, _ = cv2.Rodrigues(rvec)
            sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
            pitch = float(np.degrees(np.arctan2(-rmat[2, 0], sy)))
            yaw = float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0])))
            roll = float(np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2])))
            return HeadPose(yaw=round(yaw, 1), pitch=round(pitch, 1), roll=round(roll, 1))
        except Exception:
            return None

    @staticmethod
    def _eyes_visible(landmarks) -> bool:
        """Cheap eye-openness/visibility heuristic via eyelid landmark vertical gap."""
        try:
            def gap(ids):
                ys = [landmarks[i].y for i in ids]
                return max(ys) - min(ys)
            left_gap = gap(_LEFT_EYE_IDS)
            right_gap = gap(_RIGHT_EYE_IDS)
            return (left_gap + right_gap) / 2 > 0.008  # normalized-coord threshold
        except Exception:
            return False

    @staticmethod
    def _classify_direction(pose: HeadPose) -> str:
        yaw, pitch = pose.yaw, pose.pitch
        if pitch > (config.PITCH_FRONT_TOLERANCE + config.PITCH_DOWN_NOTE_TAKING_ALLOWANCE):
            return "down"
        if yaw > config.YAW_FRONT_TOLERANCE:
            return "right"
        if yaw < -config.YAW_FRONT_TOLERANCE:
            return "left"
        return "front"

    def _score(self, student_id: int, face_detected: bool,
               pose: Optional[HeadPose] = None, eyes_visible: bool = False) -> FaceAnalysisResult:
        w = config.ATTENTION_SCORE_WEIGHTS
        breakdown = {"looking_front": 0, "face_detected": 0, "head_upright": 0, "eyes_visible": 0}

        if not face_detected:
            return FaceAnalysisResult(
                student_id=student_id, face_detected=False,
                looking_direction="unknown", attention_score=0,
                attention_class="distracted", breakdown=breakdown,
            )

        breakdown["face_detected"] = w["face_detected"]

        direction = "unknown"
        if pose is not None:
            direction = self._classify_direction(pose)
            if direction == "front":
                breakdown["looking_front"] = w["looking_front"]
            # slight partial credit for "down" since it's often note-taking, not distraction
            elif direction == "down":
                breakdown["looking_front"] = int(w["looking_front"] * 0.5)

            if abs(pose.roll) <= config.ROLL_UPRIGHT_TOLERANCE:
                breakdown["head_upright"] = w["head_upright"]

        if eyes_visible:
            breakdown["eyes_visible"] = w["eyes_visible"]

        total = sum(breakdown.values())
        att_class = self._classify_score(total)

        return FaceAnalysisResult(
            student_id=student_id,
            face_detected=True,
            head_pose=pose,
            eyes_visible=eyes_visible,
            looking_direction=direction,
            attention_score=total,
            attention_class=att_class,
            breakdown=breakdown,
        )

    @staticmethod
    def _classify_score(score: int) -> str:
        t = config.ATTENTION_CLASS_THRESHOLDS
        if score >= t["highly_attentive"]:
            return "highly_attentive"
        if score >= t["attentive"]:
            return "attentive"
        return "distracted"
