"""
EduSense AI — Intelligent Classroom Image Analytics
Streamlit app entry point.

Run with:
    streamlit run app.py
"""
import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from modules import config
from modules.detection import StudentDetector
from modules.face_analysis import FaceAnalyzer
from modules.scoring import StudentRecord, compute_cei, compute_row_engagement, \
    engagement_summary, find_risk_zones
from modules import seating, heatmap, charts, recommendations, report

st.set_page_config(page_title="EduSense AI", page_icon="📊", layout="wide")

# ---------------------------------------------------------------------------
# Cached model loaders — heavy objects loaded once per session
# ---------------------------------------------------------------------------
@st.cache_resource
def get_detector():
    return StudentDetector()


@st.cache_resource
def get_face_analyzer():
    return FaceAnalyzer()


def run_pipeline(image_bgr: np.ndarray, participation_factor: int):
    """Runs the full detection -> face analysis -> scoring pipeline."""
    detector = get_detector()
    analyzer = get_face_analyzer()

    boxes = detector.detect(image_bgr)
    h, w = image_bgr.shape[:2]
    seats = {s.student_id: s for s in seating.assign_seats(boxes, w, h)}

    records = []
    progress = st.progress(0.0, text="Analyzing faces...")
    for i, b in enumerate(boxes):
        crop = detector.crop_student(image_bgr, b)
        face_result = analyzer.analyze_crop(b.id, crop)
        seat = seats[b.id]
        records.append(StudentRecord(
            student_id=b.id, box=b, face_result=face_result,
            row=seat.row, column=seat.column,
        ))
        progress.progress((i + 1) / max(len(boxes), 1), text="Analyzing faces...")
    progress.empty()

    cei_result = compute_cei(records, participation_factor=participation_factor)
    row_eng = compute_row_engagement(records)
    summary = engagement_summary(records)
    risk_zones = find_risk_zones(records)
    recs = recommendations.generate_recommendations(cei_result, row_eng, risk_zones, summary)

    return {
        "records": records, "cei_result": cei_result, "row_engagement": row_eng,
        "summary": summary, "risk_zones": risk_zones, "recommendations": recs,
    }


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📊 EduSense AI")
st.caption("Intelligent Classroom Image Analytics — engagement scoring is a rule-based "
           "proxy from head pose and face visibility, not a certified measure of attention. "
           "Use it as a discussion starter for teachers, not a record on individual students.")

with st.sidebar:
    st.header("Settings")
    participation_factor = st.slider(
        "Participation factor (manual input — hand-raises, verbal answers, etc.)",
        0, 100, config.DEFAULT_PARTICIPATION_FACTOR,
        help="This can't be measured from a single still image, so provide your own "
             "estimate of verbal/hands-up participation for this session.")
    class_name = st.text_input("Class / Section name", "Classroom")
    st.divider()
    st.caption("⚠️ This tool processes images of students, including minors. Ensure you "
               "have appropriate consent and follow your institution's data-privacy policy "
               "before uploading real classroom photos. Consider blurring/discarding raw "
               "images after generating aggregate reports.")

uploaded_file = st.file_uploader("Upload Classroom Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.error("Couldn't read that image — please try a different file.")
        st.stop()

    with st.spinner("Running detection + analysis pipeline..."):
        result = run_pipeline(image_bgr, participation_factor)

    records = result["records"]
    summary = result["summary"]
    cei_result = result["cei_result"]

    # --- Top metric row ---------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", summary["total_students"])
    c2.metric("Faces Detected", summary["faces_detected"])
    c3.metric("Attendance", f"{summary['attendance_pct']}%")
    c4.metric("Engagement (CEI)", f"{cei_result['cei']}%")

    st.divider()

    tab_img, tab_heat, tab_charts, tab_seating, tab_recs, tab_report = st.tabs(
        ["📷 Annotated Image", "🔥 Heatmap", "📊 Charts", "🪑 Seating Analytics",
         "🧑‍🏫 AI Recommendations", "📄 Report"]
    )

    with tab_img:
        annotated = heatmap.draw_annotated_image(image_bgr, records)
        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True,
                  caption="Green = high attention, Yellow = medium, Red = low")

    with tab_heat:
        heat_img = heatmap.draw_heatmap_overlay(image_bgr, records)
        st.image(cv2.cvtColor(heat_img, cv2.COLOR_BGR2RGB), use_container_width=True)

    with tab_charts:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(charts.engagement_pie_chart(records), use_container_width=True)
        with col2:
            st.plotly_chart(charts.row_bar_chart(result["row_engagement"]), use_container_width=True)
        st.plotly_chart(charts.cei_gauge(cei_result["cei"]), use_container_width=True)

    with tab_seating:
        st.subheader("Engagement by Row")
        st.table({"Row": list(result["row_engagement"].keys()),
                   "Engagement": [f"{v}%" for v in result["row_engagement"].values()]})

        if result["risk_zones"]:
            st.subheader("⚠️ Low-Engagement Risk Zones")
            for z in result["risk_zones"]:
                st.warning(f"**{z['label'].title()}**: {z['low_attention_count']} of "
                           f"{z['zone_size']} students showing low attention "
                           f"(zone avg. {z['avg_score']}%)")
        else:
            st.success("No concentrated low-engagement zones detected.")

    with tab_recs:
        st.subheader("AI Teacher Recommendations")
        for rec in result["recommendations"]:
            st.info(rec)

    with tab_report:
        st.subheader("Download Full PDF Report")
        if st.button("Generate PDF Report"):
            with st.spinner("Building report..."):
                annotated = heatmap.draw_annotated_image(image_bgr, records)
                tmp_path = os.path.join(tempfile.gettempdir(), "edusense_report.pdf")
                report.build_report(
                    tmp_path, image_bgr, annotated, summary, cei_result,
                    result["row_engagement"], result["risk_zones"],
                    result["recommendations"], class_name=class_name,
                )
                with open(tmp_path, "rb") as f:
                    st.download_button("📥 Download PDF", f, file_name="edusense_report.pdf",
                                        mime="application/pdf")
else:
    st.info("Upload a classroom photo to get started.")
