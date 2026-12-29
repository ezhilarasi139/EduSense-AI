"""
PDF report generation using ReportLab: uploaded image, annotated image,
CEI score, row engagement table, and recommendations.
"""
import io
from datetime import datetime
from typing import List, Dict

import cv2
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def _cv2_to_rl_image(image_bgr, max_width_cm=16):
    """Convert an OpenCV BGR array to a ReportLab flowable Image."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    success, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    bio = io.BytesIO(buf.tobytes())

    h, w = image_bgr.shape[:2]
    max_w = max_width_cm * cm
    max_h = max_w * h / w
    return RLImage(bio, width=max_w, height=max_h)


def build_report(
    output_path: str,
    original_image_bgr,
    annotated_image_bgr,
    summary: Dict,
    cei_result: Dict,
    row_engagement: Dict[str, float],
    risk_zones: List[Dict],
    recommendations: List[str],
    class_name: str = "Classroom",
) -> str:
    doc = SimpleDocTemplate(output_path, pagesize=A4,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=20)
    h2 = styles["Heading2"]
    body = styles["BodyText"]

    story = []

    story.append(Paragraph("EduSense AI — Classroom Engagement Report", title_style))
    story.append(Paragraph(f"{class_name} • Generated {datetime.now().strftime('%d %b %Y, %H:%M')}", body))
    story.append(Spacer(1, 0.6 * cm))

    # Summary table
    summary_rows = [
        ["Total Students", summary["total_students"]],
        ["Faces Detected", summary["faces_detected"]],
        ["Attendance", f"{summary['attendance_pct']}%"],
        ["Attentive Students", summary["attentive_students"]],
        ["Looking Away", summary["looking_away_students"]],
        ["Engagement", f"{summary['engagement_pct']}%"],
        ["Classroom Engagement Index (CEI)", f"{cei_result['cei']}%"],
    ]
    t = Table(summary_rows, colWidths=[8 * cm, 6 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 0.8 * cm))

    # CEI component breakdown
    story.append(Paragraph("CEI Component Breakdown", h2))
    comp_rows = [["Component", "Score", "Weight"]]
    weight_labels = {"attention": "35%", "face_visibility": "25%",
                      "head_orientation": "25%", "participation_factor": "15%"}
    for k, v in cei_result["components"].items():
        comp_rows.append([k.replace("_", " ").title(), f"{v}", weight_labels.get(k, "")])
    ct = Table(comp_rows, colWidths=[7 * cm, 4 * cm, 3 * cm])
    ct.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e0e7ff")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
    ]))
    story.append(ct)
    story.append(Spacer(1, 0.8 * cm))

    # Row engagement
    story.append(Paragraph("Seating Row Engagement", h2))
    row_rows = [["Row", "Engagement"]] + [[r, f"{s}%"] for r, s in row_engagement.items()]
    rt = Table(row_rows, colWidths=[6 * cm, 6 * cm])
    rt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dcfce7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
    ]))
    story.append(rt)
    story.append(Spacer(1, 0.8 * cm))

    # Risk zones
    if risk_zones:
        story.append(Paragraph("Low-Engagement Risk Zones", h2))
        for z in risk_zones:
            story.append(Paragraph(
                f"• <b>{z['label'].title()}</b>: {z['low_attention_count']} of "
                f"{z['zone_size']} students showing low attention "
                f"(zone avg. {z['avg_score']}%)", body))
        story.append(Spacer(1, 0.8 * cm))

    # Recommendations
    story.append(Paragraph("AI Teacher Recommendations", h2))
    for rec in recommendations:
        story.append(Paragraph(f"• {rec}", body))
    story.append(Spacer(1, 1 * cm))

    # Images
    story.append(Paragraph("Uploaded Classroom Image", h2))
    story.append(_cv2_to_rl_image(original_image_bgr))
    story.append(Spacer(1, 0.8 * cm))

    story.append(Paragraph("AI-Annotated Image", h2))
    story.append(_cv2_to_rl_image(annotated_image_bgr))

    doc.build(story)
    return output_path
