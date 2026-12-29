"""
Student (person) detection using YOLOv8.

Downloads yolov8n.pt automatically on first run (requires internet once).
"""
from dataclasses import dataclass
from typing import List
import numpy as np

from . import config


@dataclass
class StudentBox:
    id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def width(self):
        return self.x2 - self.x1

    @property
    def height(self):
        return self.y2 - self.y1


class StudentDetector:
    """Wraps YOLOv8 for person-class detection, filtered/cleaned for classroom photos."""

    def __init__(self, model_path: str = config.YOLO_MODEL,
                 confidence_threshold: float = config.YOLO_CONFIDENCE_THRESHOLD):
        from ultralytics import YOLO  # local import: keeps module importable without ultralytics installed
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold

    def detect(self, image: np.ndarray) -> List[StudentBox]:
        """
        Run detection on a BGR image (as read by cv2.imread).
        Returns a list of StudentBox, filtered to the 'person' class only,
        with light NMS-based de-duplication for overlapping desks.
        """
        results = self.model(image, verbose=False)[0]
        boxes: List[StudentBox] = []

        for i, box in enumerate(results.boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id != config.YOLO_PERSON_CLASS_ID:
                continue
            if conf < self.confidence_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append(StudentBox(
                id=len(boxes),
                x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                confidence=round(conf, 3),
            ))

        return self._filter_overlaps(boxes)

    @staticmethod
    def _filter_overlaps(boxes: List[StudentBox], iou_thresh: float = 0.6) -> List[StudentBox]:
        """Drop near-duplicate boxes (common in dense classroom rows) via simple IoU suppression."""
        def iou(a: StudentBox, b: StudentBox) -> float:
            xi1, yi1 = max(a.x1, b.x1), max(a.y1, b.y1)
            xi2, yi2 = min(a.x2, b.x2), min(a.y2, b.y2)
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            area_a = a.width * a.height
            area_b = b.width * b.height
            union = area_a + area_b - inter
            return inter / union if union > 0 else 0

        boxes_sorted = sorted(boxes, key=lambda b: b.confidence, reverse=True)
        kept: List[StudentBox] = []
        for b in boxes_sorted:
            if all(iou(b, k) < iou_thresh for k in kept):
                kept.append(b)

        # re-assign sequential ids after filtering
        for i, b in enumerate(kept):
            b.id = i
        return kept

    def crop_student(self, image: np.ndarray, box: StudentBox, upper_body_only: bool = True) -> np.ndarray:
        """
        Crop a student's region for downstream face analysis.
        upper_body_only crops the top ~55% of the bbox (head/shoulders) to
        speed up face mesh and reduce false positives from desks/torsos.
        """
        y2 = box.y1 + int(box.height * 0.55) if upper_body_only else box.y2
        return image[box.y1:y2, box.x1:box.x2]
