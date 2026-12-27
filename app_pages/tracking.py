import pandas as pd
import streamlit as st

import db
from dataset_config import DATASETS


st.title("Track a complaint", icon=":material/local_shipping:")
ticket = st.text_input(
    "Ticket ID",
    placeholder="CIQ-20261226-ABC123",
    key="track_ticket_id",
)
if ticket:
    detail = db.get_by_ticket(ticket)
    if not detail:
        st.warning("No complaint was found for that ticket ID.", icon=":material/search_off:")
    else:
        st.success(f"Ticket found: {detail['ticket_id']}", icon=":material/check_circle:")
        dataset = DATASETS[detail["dataset_key"]]
        st.caption(
            f"Dataset: {dataset['label']} — category taxonomy: {dataset['taxonomy']}."
        )
        cols = st.columns(4)
        cols[0].metric("Status", detail["status"])
        cols[1].metric("Department", detail["department"])
        cols[2].metric("Priority", detail["priority"])
        cols[3].metric("Category", detail["category"])
        st.subheader("Complaint details")
        st.write(detail["text"])
        st.caption(f"Submitted: {detail['created_at']}")
        st.subheader("Status history")
        st.dataframe(
            pd.DataFrame(detail["status_history"]),
            hide_index=True,
            alt="Status changes for the selected complaint",
        )
