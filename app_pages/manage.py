import pandas as pd
import streamlit as st

import db
from dataset_config import DATASETS, departments_for


st.title("Complaint management", icon=":material/inbox:")
dataset_key = st.session_state.get("active_dataset_key", "synthetic")
st.caption(f"Managing {DATASETS[dataset_key]['label']} complaint records.")

rows = db.all_rows(dataset_key)
df = pd.DataFrame(rows)
if df.empty:
    st.info("No complaints are available in this dataset yet.", icon=":material/info:")
else:
    search = st.text_input(
        "Search ticket ID or complaint text",
        placeholder="CIQ- or keywords",
        key="manage_search",
    )
    filter_cols = st.columns(4)
    category = filter_cols[0].selectbox(
        "Category", ["All"] + sorted(df["category"].dropna().unique().tolist())
    )
    department = filter_cols[1].selectbox(
        "Department", ["All"] + sorted(df["department"].dropna().unique().tolist())
    )
    priority = filter_cols[2].selectbox("Priority", ["All", "High", "Medium", "Low"])
    status = filter_cols[3].selectbox("Status", ["All"] + list(db.VALID_STATUSES))

    view = df.copy()
    if search:
        needle = search.lower()
        view = view[
            view["ticket_id"].fillna("").str.lower().str.contains(needle, regex=False)
            | view["text"].fillna("").str.lower().str.contains(needle, regex=False)
        ]
    if category != "All":
        view = view[view["category"] == category]
    if department != "All":
        view = view[view["department"] == department]
    if priority != "All":
        view = view[view["priority"] == priority]
    if status != "All":
        view = view[view["status"] == status]

    st.dataframe(
        view,
        hide_index=True,
        column_config={
            "confidence": st.column_config.NumberColumn(
                "Confidence", format="%.1%%"
            )
        },
        alt="Filtered complaint management records",
    )

    if view.empty:
        st.info("No complaints match the selected filters.", icon=":material:info:")
    else:
        st.subheader("Update a complaint")
        ticket = st.selectbox(
            "Ticket",
            view["ticket_id"].dropna().tolist(),
            key="manage_ticket",
        )
        detail = db.get_by_ticket(ticket)
        if detail:
            left, right = st.columns(2)
            with left:
                new_status = st.selectbox(
                    "Status",
                    list(db.VALID_STATUSES),
                    index=list(db.VALID_STATUSES).index(detail["status"]),
                    key="manage_status",
                )
                if st.button(
                    "Update status",
                    icon=":material/update:",
                    type="primary",
                    key="manage_update_status",
                ):
                    db.update_status(ticket, new_status)
                    st.success("Status updated.", icon=":material/check_circle:")
                    st.rerun()
            with right:
                departments = sorted(
                    set(departments_for(dataset_key).values()) | {"Manual Review"}
                )
                current_index = (
                    departments.index(detail["department"])
                    if detail["department"] in departments
                    else 0
                )
                new_department = st.selectbox(
                    "Assigned department",
                    departments,
                    index=current_index,
                    key="manage_department",
                )
                if st.button(
                    "Assign department",
                    icon=":material/person_add:",
                    type="primary",
                    key="manage_assign_department",
                ):
                    db.assign_department(ticket, new_department)
                    st.success(
                        "Department assignment saved.",
                        icon=":material/check_circle:",
                    )
                    st.rerun()

            note = st.text_area(
                "Internal note", height=100, key="manage_internal_note"
            )
            if st.button(
                "Add note",
                icon=":material/note_add:",
                key="manage_add_note",
            ):
                try:
                    db.add_note(ticket, note)
                    st.success(
                        "Internal note added.", icon=":material/check_circle:"
                    )
                    st.rerun()
                except ValueError as error:
                    st.error(str(error), icon=":material/error:")

            with st.expander("Complaint details", icon=":material/description:"):
                st.write(detail["text"])
                st.caption(f"Submitted: {detail['created_at']}")
                st.write("**Status history**")
                st.dataframe(
                    pd.DataFrame(detail["status_history"]),
                    hide_index=True,
                    alt="Status changes for the selected complaint",
                )
