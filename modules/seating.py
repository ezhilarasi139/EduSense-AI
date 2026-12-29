"""
Seating zone assignment.

Buckets each detected student into a Row (Front/Middle/Back) and Column
(Left/Center/Right) using their bbox position relative to the whole image.
This is a heuristic based on vertical/horizontal position — for classrooms
photographed at a fixed angle, replace `assign_row`/`assign_column` with
calibrated desk-line coordinates for more accuracy.
"""
from dataclasses import dataclass
from typing import List
from . import config


@dataclass
class SeatAssignment:
    student_id: int
    row: str
    column: str


def assign_row(box_center_y: int, image_height: int) -> str:
    """
    Row is inferred from vertical position AND box size — students further
    back (Front row, since near-camera = bigge* in typical classroom photos
    shot from the front) appear larger/lower in frame. Here we use simple
    horizontal thirds of the image height as the default heuristic.
    """
    third = image_height / 3
    if box_center_y < third:
        return "Back"     # small & high in frame = further from camera
    elif box_center_y < 2 * third:
        return "Middle"
    return "Front"         # large & low in frame = closest to camera


def assign_column(box_center_x: int, image_width: int) -> str:
    third = image_width / 3
    if box_center_x < third:
        return "Left"
    elif box_center_x < 2 * third:
        return "Center"
    return "Right"


def assign_seats(boxes, image_width: int, image_height: int) -> List[SeatAssignment]:
    """boxes: list of detection.StudentBox"""
    assignments = []
    for b in boxes:
        cx, cy = b.center
        assignments.append(SeatAssignment(
            student_id=b.id,
            row=assign_row(cy, image_height),
            column=assign_column(cx, image_width),
        ))
    return assignments
