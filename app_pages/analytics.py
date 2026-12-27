import pandas as pd
import streamlit as st

import db
from dataset_config import DATASETS


st.title("Analytics", icon=":material/analytics:")
dataset_key = st.session_state.get("active_dataset_key", "synthetic")
st.caption(f"Analytics for {DATASETS[dataset_key]['label']}.")
rows = db.all_rows(dataset_key)
df = pd.DataFrame(rows)
if df.empty:
    st.info(
        f"Submit {DATASETS[dataset_key]['label']} complaints to populate analytics.",
        icon=":material/info:",
    )
else:
    first, second = st.columns(2)
    sentiment = df["sentiment"].fillna("Neutral").value_counts().rename_axis("Sentiment").reset_index(name="Count")
    priority = df["priority"].fillna("Low").value_counts().rename_axis("Priority").reset_index(name="Count")
    with first:
        st.subheader("Sentiment distribution")
        st.echarts_chart({
            "tooltip": {"trigger": "item"},
            "dataset": {"source": sentiment},
            "series": [{"type": "pie", "radius": "68%", "encode": {"itemName": "Sentiment", "value": "Count"}}],
        }, alt="Distribution of detected complaint sentiment")
    with second:
        st.subheader("Priority distribution")
        st.echarts_chart({
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": priority},
            "xAxis": {"type": "category"},
            "yAxis": {},
            "series": [{"type": "bar", "encode": {"x": "Priority", "y": "Count"}}],
        }, alt="Distribution of high, medium, and low complaint priorities")

    temp = df.copy()
    temp["month"] = pd.to_datetime(
        temp["created_at"], utc=True, errors="coerce"
    ).dt.strftime("%Y-%m")
    monthly = temp.dropna(subset=["month"]).groupby("month").size().rename_axis("Month").reset_index(name="Complaints")
    st.subheader("Monthly complaint trend")
    if not monthly.empty:
        st.echarts_chart({
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": monthly},
            "xAxis": {"type": "category"},
            "yAxis": {},
            "series": [{"type": "line", "smooth": True, "encode": {"x": "Month", "y": "Complaints"}}],
        }, alt="Monthly complaint submission trend")

    status_counts = df["status"].fillna("Pending").value_counts().rename_axis("Status").reset_index(name="Count")
    st.subheader("Resolution status")
    st.echarts_chart({
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": status_counts},
        "xAxis": {"type": "category"},
        "yAxis": {},
        "series": [{"type": "bar", "encode": {"x": "Status", "y": "Count"}}],
    }, alt="Complaint counts by resolution status")
