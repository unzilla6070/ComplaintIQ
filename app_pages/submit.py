import streamlit as st

import db
from dataset_config import DATASETS
from model_registry import load_models
from nlp import analyze


st.title("Submit a complaint", icon=":material/add_circle:")
st.caption("Provide a title and detailed description for classification and routing.")

dataset_key = st.session_state.get("active_dataset_key", "synthetic")
models, _ = load_models(dataset_key)
st.caption(
    f"Classifying against {DATASETS[dataset_key]['label']} "
    f"({DATASETS[dataset_key]['taxonomy']})."
)
algorithm = st.segmented_control(
    "Classification model",
    list(models),
    default="Logistic Regression",
    key="submit_model",
)

with st.form("submit_complaint", clear_on_submit=False):
    title = st.text_input(
        "Complaint title",
        max_chars=200,
        placeholder="For example: Package was not delivered",
        key="submit_title",
    )
    text = st.text_area(
        "Complaint description",
        height=170,
        max_chars=5000,
        placeholder="Describe what happened, including relevant dates or reference numbers.",
        key="submit_text",
    )
    submitted = st.form_submit_button(
        "Analyze and submit",
        icon=":material/send:",
        type="primary",
        key="submit_complaint_button",
    )

if submitted:
    if not text.strip():
        st.error("A complaint description is required.", icon=":material/error:")
    else:
        result = analyze(text, models[algorithm], dataset_key)
        ticket = db.save(text, result, title, dataset_key)
        st.session_state["last_ticket"] = ticket
        st.success(f"Complaint submitted successfully. Ticket: {ticket}", icon=":material/check_circle:")
        cols = st.columns(4)
        cols[0].metric("Category", result["category"])
        cols[1].metric("Department", result["department"])
        cols[2].metric("Sentiment", result["sentiment"])
        cols[3].metric("Priority", result["priority"])
        confidence_label = "Low confidence / manual review" if result["manual_review"] else f"{result['confidence']:.1%}"
        st.info(f"Model confidence: {confidence_label}", icon=":material/query_stats:")
        st.caption("Confidence is a model probability and should not be interpreted as a calibrated business risk score.")
        with st.expander("View NLP preprocessing", icon=":material/psychology:"):
            for name, value in result["steps"].items():
                st.write(f"**{name}:** {value}")
