import pandas as pd
import streamlit as st

import db
from dataset_config import DATASETS


st.title("Operations dashboard", icon=":material/dashboard:")
dataset_key = st.session_state.get("active_dataset_key", "synthetic")
st.caption(
    f"Complaint inventory and resolution status for "
    f"{DATASETS[dataset_key]['label']}."
)

rows = db.all_rows(dataset_key)
df = pd.DataFrame(rows)
if df.empty:
    st.info(
        f"No {DATASETS[dataset_key]['label']} complaints have been submitted yet.",
        icon=":material/info:",
    )
else:
    with st.container(horizontal=True):
        st.metric("Total complaints", len(df), border=True)
        st.metric("Pending", int((df["status"] == "Pending").sum()), border=True)
        st.metric("In progress", int((df["status"] == "In Progress").sum()), border=True)
        st.metric("Resolved", int((df["status"] == "Resolved").sum()), border=True)
        st.metric("High priority", int((df["priority"] == "High").sum()), border=True)

    left, right = st.columns(2)
    category = df["category"].fillna("Manual Review").value_counts().rename_axis("Category").reset_index(name="Count")
    department = df["department"].fillna("Unassigned").value_counts().rename_axis("Department").reset_index(name="Count")
    with left:
        st.subheader("Complaints by category")
        st.echarts_chart({
            "tooltip": {"trigger": "axis"},
            "dataset": {"source": category},
            "xAxis": {"type": "category"},
            "yAxis": {},
            "series": [{"type": "bar", "encode": {"x": "Category", "y": "Count"}}],
        }, alt="Complaint counts by category")
    with right:
        st.subheader("Complaints by department")
        st.echarts_chart({
            "tooltip": {"trigger": "item"},
            "dataset": {"source": department},
            "series": [{
                "type": "pie",
                "radius": ["35%", "68%"],
                "encode": {"itemName": "Department", "value": "Count"},
            }],
        }, alt="Distribution of complaints across departments")

    st.subheader("Recent complaints")
    st.dataframe(
        df.head(15),
        hide_index=True,
        column_config={
            "ticket_id": st.column_config.TextColumn("Ticket"),
            "text": st.column_config.TextColumn("Complaint", width="large"),
            "confidence": st.column_config.NumberColumn("Confidence", format="%.1%%"),
        },
        alt="The 15 most recent complaint records",
    )
