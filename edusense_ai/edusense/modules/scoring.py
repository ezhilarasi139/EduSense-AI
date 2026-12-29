"""
Classroom-level scoring: Classroom Engagement Index (CEI), per-row engagement,
and low-engagement risk-cluster detection.
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict
import statistics

from . import config


@dataclass
class StudentRecord:
    """Merged view of one student's detection + face analysis + seat, used
    everywhere downstream (heatmap, charts, report)."""
    student_id: int
    box: object              # detection.StudentBox
    face_result: object      # face_analysis.FaceAnalysisResult
    row: str
    column: str


def compute_cei(records: List[StudentRecord], participation_factor: int = None) -> Dict:
    """
    Classroom Engagement Index, per spec:
      Attention 35% + Face visibility 25% + Head orientation 25% + Participation 15%
    Each sub-component is 0-100.
    """
    if not records:
        return {"cei": 0, "components": {}}

    if participation_factor is None:
        participation_factor = config.DEFAULT_PARTICIPATION_FACTOR

    attention_avg = statistics.mean(r.face_result.attention_score for r in records)

    face_visible_pct = 100 * sum(1 for r in records if r.face_result.face_detected) / len(records)

    front_facing_pct = 100 * sum(
        1 for r in records
        if r.face_result.face_detected and r.face_result.looking_direction in ("front", "down")
    ) / len(records)

    components = {
        "attention": round(attention_avg, 1),
        "face_visibility": round(face_visible_pct, 1),
        "head_orientation": round(front_facing_pct, 1),
        "participation_factor": participation_factor,
    }

    w = config.CEI_WEIGHTS
    cei = (
        components["attention"] * w["attention"]
        + components["face_visibility"] * w["face_visibility"]
        + components["head_orientation"] * w["head_orientation"]
        + components["participation_factor"] * w["participation_factor"]
    )

    return {"cei": round(cei, 1), "components": components}


def compute_row_engagement(records: List[StudentRecord]) -> Dict[str, float]:
    by_row = defaultdict(list)
    for r in records:
        by_row[r.row].append(r.face_result.attention_score)

    return {
        row: round(statistics.mean(scores), 1) if scores else 0.0
        for row, scores in by_row.items()
    }


def engagement_summary(records: List[StudentRecord]) -> Dict:
    total = len(records)
    attentive = sum(1 for r in records if r.face_result.attention_class in ("attentive", "highly_attentive"))
    distracted = total - attentive
    faces_found = sum(1 for r in records if r.face_result.face_detected)

    return {
        "total_students": total,
        "faces_detected": faces_found,
        "attendance_pct": round(100 * faces_found / total, 1) if total else 0,
        "attentive_students": attentive,
        "looking_away_students": distracted,
        "engagement_pct": round(100 * attentive / total, 1) if total else 0,
    }


def find_risk_zones(records: List[StudentRecord]) -> List[Dict]:
    """
    Group students by (row, column) zone and flag zones where a cluster of
    students score below the risk threshold — more actionable than listing
    individuals per the spec ("High Risk Zone: Back-right corner").
    """
    zones = defaultdict(list)
    for r in records:
        zones[(r.row, r.column)].append(r)

    risk_zones = []
    for (row, col), members in zones.items():
        low = [m for m in members if m.face_result.attention_score < config.RISK_ZONE_SCORE_THRESHOLD]
        if len(low) >= config.RISK_CLUSTER_MIN_STUDENTS:
            risk_zones.append({
                "zone": f"{row}-{col}",
                "label": f"{row} {col.lower()}" if col != "Center" else f"{row} center",
                "low_attention_count": len(low),
                "zone_size": len(members),
                "avg_score": round(statistics.mean(m.face_result.attention_score for m in members), 1),
            })

    return sorted(risk_zones, key=lambda z: z["low_attention_count"], reverse=True)
