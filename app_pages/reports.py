import pandas as pd
import streamlit as st

import db
from dataset_config import DATASETS
from reports import complaints_csv, pdf_report


st.title("Reports", icon=":material/description:")
dataset_key = st.session_state.get("active_dataset_key", "synthetic")
st.caption(f"Reports include {DATASETS[dataset_key]['label']} complaint records.")
rows = db.all_rows(dataset_key)
df = pd.DataFrame(rows)
if df.empty:
    st.info(
        "There are no complaint records in this dataset to export.",
        icon=":material/info:",
    )
else:
    status = st.segmented_control(
        "Status",
        ["All"] + list(db.VALID_STATUSES),
        default="All",
    )
    filtered = df if status == "All" else df[df["status"] == status]
    st.dataframe(
        filtered,
        hide_index=True,
        alt="Complaint records included in the selected dataset report",
    )
    left, right = st.columns(2)
    with left:
        st.download_button(
            "Download complaint CSV",
            complaints_csv(filtered),
            file_name="complaintiq_report.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    with right:
        try:
            pdf = pdf_report(filtered)
            st.download_button(
                "Download complaint PDF",
                pdf,
                file_name="complaintiq_report.pdf",
                mime="application/pdf",
                icon=":material/download:",
            )
        except RuntimeError as error:
            st.warning(str(error), icon=":material/warning:")
