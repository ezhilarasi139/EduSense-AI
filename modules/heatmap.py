"""
Draws the annotated classroom image: bounding boxes colored by attention
zone (green/yellow/red) plus a soft translucent heatmap overlay.
"""
from typing import List
import cv2
import numpy as np

from . import config


def _zone_color(score: int):
    t = config.ZONE_THRESHOLDS
    if score >= t["high"]:
        return config.ZONE_COLORS["high"]
    if score >= t["medium"]:
        return config.ZONE_COLORS["medium"]
    return config.ZONE_COLORS["low"]


def draw_annotated_image(image_bgr: np.ndarray, records: List) -> np.ndarray:
    """
    records: list of scoring.StudentRecord
    Draws a bounding box + score label per student, colored by attention zone.
    Returns a new BGR image (does not mutate input).
    """
    out = image_bgr.copy()
    for r in records:
        b = r.box
        color_rgb = _zone_color(r.face_result.attention_score)
        color_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])

        cv2.rectangle(out, (b.x1, b.y1), (b.x2, b.y2), color_bgr, 2)

        label = f"{r.face_result.attention_score}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (b.x1, b.y1 - th - 8), (b.x1 + tw + 6, b.y1), color_bgr, -1)
        cv2.putText(out, label, (b.x1 + 3, b.y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def draw_heatmap_overlay(image_bgr: np.ndarray, records: List, alpha: float = 0.35) -> np.ndarray:
    """
    Builds a soft Gaussian-blurred heatmap layer (per-zone color, weighted by
    each student's bbox area) and alpha-blends it over the original image.
    """
    h, w = image_bgr.shape[:2]
    heat_layer = np.zeros((h, w, 3), dtype=np.float32)
    weight_layer = np.zeros((h, w), dtype=np.float32)

    for r in records:
        b = r.box
        color_rgb = _zone_color(r.face_result.attention_score)
        color_bgr = np.array([color_rgb[2], color_rgb[1], color_rgb[0]], dtype=np.float32)

        mask = np.zeros((h, w), dtype=np.float32)
        cx, cy = b.center
        radius = max(b.width, b.height) // 2 + 15
        cv2.circle(mask, (cx, cy), radius, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=radius / 2)

        for c in range(3):
            heat_layer[:, :, c] += mask * color_bgr[c]
        weight_layer += mask

    weight_layer_safe = np.clip(weight_layer, 1e-6, None)
    heat_normalized = heat_layer / weight_layer_safe[:, :, None]
    heat_normalized = np.clip(heat_normalized, 0, 255).astype(np.uint8)

    coverage = np.clip(weight_layer, 0, 1)[:, :, None]
    blended = image_bgr.astype(np.float32) * (1 - alpha * coverage) + \
              heat_normalized.astype(np.float32) * (alpha * coverage)

    return np.clip(blended, 0, 255).astype(np.uint8)
