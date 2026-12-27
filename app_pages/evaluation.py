import pandas as pd
import streamlit as st

from dataset_config import DATASETS
from model_registry import load_models


st.title("Model evaluation", icon=":material/query_stats:")
dataset_key = st.session_state.get("active_dataset_key", "synthetic")
dataset = DATASETS[dataset_key]
models, metrics = load_models(dataset_key)
sample_result = next(iter(metrics.values()))
stats = sample_result["dataset_stats"]
st.caption(
    f"Source: {dataset['label']} — {dataset['source']}. "
    f"Training records: {stats['usable_count']:,}; "
    f"held-out records: {sample_result['test_size']:,}."
)
st.warning(
    "These metrics describe only the selected dataset's stratified held-out sample; "
    "they are not calibrated production-performance estimates.",
    icon=":material/info:",
)
comparison = []
for name, result in metrics.items():
    comparison.append({
        "Model": name,
        "Accuracy": result["accuracy"],
        "Macro F1": result["macro_f1"],
        "Weighted F1": result["weighted_f1"],
        "Train samples": result["train_size"],
        "Test samples": result["test_size"],
    })
st.subheader("Model comparison")
st.dataframe(
    pd.DataFrame(comparison),
    hide_index=True,
    column_config={
        "Accuracy": st.column_config.NumberColumn(format="%.1%%"),
        "Macro F1": st.column_config.NumberColumn(format="%.3f"),
        "Weighted F1": st.column_config.NumberColumn(format="%.3f"),
    },
    alt="Accuracy and F1 comparison for the trained classifiers",
)

selected = st.selectbox("Classifier", list(models))
result = metrics[selected]
st.subheader("Classification report")
report = pd.DataFrame(result["report"]).T.reset_index(names="Category")
st.dataframe(report, hide_index=True, alt="Per-category precision, recall, and F1 report")

labels = result["labels"]
matrix = pd.DataFrame(result["matrix"], index=labels, columns=labels)
st.subheader("Confusion matrix")
st.dataframe(
    matrix,
    alt="Held-out test confusion matrix for actual and predicted categories",
)
