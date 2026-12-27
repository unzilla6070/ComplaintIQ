import streamlit as st

import db
from dataset_config import DATASET_LABELS, DATASETS, dataset_key_for_label


st.set_page_config(
    page_title="ComplaintIQ",
    page_icon=":material/dashboard:",
    layout="wide",
)

db.connect().close()

if "active_dataset" not in st.session_state:
    st.session_state["active_dataset"] = DATASET_LABELS[0]
active_dataset_label = st.sidebar.selectbox(
    "Complaint dataset",
    DATASET_LABELS,
    key="active_dataset",
)
active_dataset_key = dataset_key_for_label(active_dataset_label)
st.session_state["active_dataset_key"] = active_dataset_key
st.sidebar.caption(DATASETS[active_dataset_key]["taxonomy"])

pages = {
    "Overview": [
        st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", help="View complaint volume, status, priorities, and distribution trends."),
        st.Page("app_pages/submit.py", title="Submit complaint", icon=":material/add_circle:", help="Submit a complaint for classification and department routing."),
        st.Page("app_pages/manage.py", title="Complaint management", icon=":material/inbox:", help="Search, review, assign, update, and annotate complaints."),
        st.Page("app_pages/tracking.py", title="Track a complaint", icon=":material/local_shipping:", help="Find a ticket and view its current status and history."),
    ],
    "Analysis": [
        st.Page("app_pages/analytics.py", title="Analytics", icon=":material/analytics:", help="Explore category, department, sentiment, and monthly complaint patterns."),
        st.Page("app_pages/evaluation.py", title="Model evaluation", icon=":material/query_stats:", help="Compare classifiers and review held-out test metrics."),
        st.Page("app_pages/dataset.py", title="Dataset management", icon=":material/database:", help="Inspect, validate, import, and export the training dataset."),
        st.Page("app_pages/hmm.py", title="HMM & POS tagging", icon=":material/account_tree:", help="View the five-step Hidden Markov Model and Viterbi demonstration."),
    ],
    "Workspace": [
        st.Page("app_pages/reports.py", title="Reports", icon=":material/description:", help="Download CSV or PDF complaint reports."),
        st.Page("app_pages/about.py", title="About", icon=":material/info:", help="Project scope, methodology, limitations, and references."),
    ],
}

page = st.navigation(pages, position="sidebar")
page.run()
