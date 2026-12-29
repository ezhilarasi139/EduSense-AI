"""
Rule-based teacher recommendation engine. Deliberately simple/explainable
per the spec — no ML, just thresholds on the computed analytics.
"""
from typing import List, Dict


def generate_recommendations(cei_result: Dict, row_engagement: Dict[str, float],
                              risk_zones: List[Dict], summary: Dict) -> List[str]:
    recs = []

    cei = cei_result["cei"]
    if cei < 70:
        recs.append("Overall engagement is below 70% — consider introducing a quiz, "
                     "discussion, or short activity to re-engage the class.")

    back_score = row_engagement.get("Back")
    if back_score is not None and back_score < 60:
        recs.append(f"Back row engagement is low ({back_score}%) — ask more direct "
                     "questions to students in the back and consider moving around "
                     "the classroom more frequently.")

    front_score = row_engagement.get("Front")
    middle_score = row_engagement.get("Middle")
    if front_score is not None and back_score is not None and (front_score - back_score) > 20:
        recs.append("There's a large engagement gap between front and back rows — "
                     "consider rotating seating periodically so attention isn't "
                     "concentrated near the front.")

    for zone in risk_zones:
        recs.append(f"High Risk Zone: {zone['label'].title()} — "
                     f"{zone['low_attention_count']} students showing low attention. "
                     "Consider a targeted check-in or proximity visit to this area.")

    face_vis = cei_result["components"].get("face_visibility", 100)
    if face_vis < 70:
        recs.append("A significant number of faces weren't clearly visible (heads down "
                     "or turned away) — consider a brief pause to regain visual attention "
                     "before continuing.")

    if summary.get("looking_away_students", 0) > summary.get("attentive_students", 1):
        recs.append("More students appear distracted than attentive right now — "
                     "introduce a short activity or change of pace after the current "
                     "explanation.")

    if not recs:
        recs.append("Engagement looks strong across the classroom — keep up the "
                     "current pacing and interaction style.")

    return recs
