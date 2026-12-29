"""
Plotly chart builders used by the Streamlit dashboard.
Each function returns a plotly.graph_objects.Figure — call st.plotly_chart(fig)
on the result in app.py.
"""
from collections import Counter
from typing import List, Dict
import plotly.graph_objects as go


CLASS_LABELS = {
    "highly_attentive": "Highly Attentive",
    "attentive": "Attentive",
    "distracted": "Distracted",
}
CLASS_COLORS = {
    "highly_attentive": "#22c55e",
    "attentive": "#eab308",
    "distracted": "#ef4444",
}


def engagement_pie_chart(records: List) -> go.Figure:
    counts = Counter(r.face_result.attention_class for r in records)
    labels = [CLASS_LABELS[k] for k in counts.keys()]
    values = list(counts.values())
    colors = [CLASS_COLORS[k] for k in counts.keys()]

    fig = go.Figure(data=[go.Pie(
        labels=labels, values=values, marker=dict(colors=colors),
        hole=0.45, textinfo="label+percent",
    )])
    fig.update_layout(title="Engagement Categories", showlegend=True, height=380)
    return fig


def row_bar_chart(row_engagement: Dict[str, float]) -> go.Figure:
    order = ["Front", "Middle", "Back"]
    rows = [r for r in order if r in row_engagement]
    scores = [row_engagement[r] for r in rows]
    colors = ["#22c55e" if s >= 80 else "#eab308" if s >= 60 else "#ef4444" for s in scores]

    fig = go.Figure(data=[go.Bar(x=rows, y=scores, marker_color=colors, text=scores, textposition="outside")])
    fig.update_layout(title="Engagement by Seating Row", yaxis_title="Avg. Attention Score",
                       yaxis_range=[0, 105], height=380)
    return fig


def cei_gauge(cei_value: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=cei_value,
        title={"text": "Classroom Engagement Index"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#3b82f6"},
            "steps": [
                {"range": [0, 60], "color": "#fee2e2"},
                {"range": [60, 80], "color": "#fef9c3"},
                {"range": [80, 100], "color": "#dcfce7"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 3},
                "thickness": 0.8,
                "value": cei_value,
            },
        },
    ))
    fig.update_layout(height=350)
    return fig
