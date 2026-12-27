import pandas as pd
import streamlit as st

from dataset_config import DATASETS
from nlp import validate_dataset


st.title("Dataset management", icon=":material/database:")
dataset_key = st.session_state.get("active_dataset_key", "synthetic")
dataset = DATASETS[dataset_key]
df, stats = validate_dataset(dataset["path"])

with st.container(border=True):
    st.subheader(dataset["label"])
    first, second, third = st.columns(3)
    first.metric("Usable records", f"{stats['usable_count']:,}")
    second.metric("Categories", len(stats["category_counts"]))
    third.metric("Invalid or duplicate rows", stats["removed_count"])
    st.caption(f"Taxonomy: {dataset['taxonomy']}.")
    st.caption(f"Source: {dataset['source']}.")
    if dataset_key == "cfpb":
        st.caption(
            f"Mirror population: {dataset['source_record_count']:,} CFPB records; "
            f"local sample: {stats['usable_count']:,} narratives."
        )
        st.markdown(
            f"[Official CFPB database]({dataset['official_url']}) · "
            f"[Public-domain mirror]({dataset['source_url']})"
        )
        dates = pd.to_datetime(df["date_received"], errors="coerce")
        if dates.notna().any():
            st.caption(
                f"Sample complaint dates: {dates.min():%Y-%m-%d} to "
                f"{dates.max():%Y-%m-%d}."
            )

st.subheader("Category counts")
category_counts = (
    df["category"].value_counts().rename_axis("Category").reset_index(name="Records")
)
st.dataframe(
    category_counts,
    hide_index=True,
    alt=f"Record counts for the {dataset['label']} categories",
)

st.subheader("Dataset preview")
st.dataframe(
    df.head(100),
    hide_index=True,
    alt=f"Preview of the {dataset['label']} training records",
)

if dataset_key == "synthetic":
    st.subheader("Import synthetic demo data")
    st.caption(
        "Imports must use the existing six e-commerce labels. CFPB financial "
        "products belong in the separate CFPB dataset and cannot replace this taxonomy."
    )
    uploaded = st.file_uploader(
        "Upload a CSV with text and category columns",
        type=["csv"],
        key="synthetic_dataset_upload",
    )
    if uploaded:
        try:
            imported = pd.read_csv(uploaded)
            required = {"text", "category"}
            missing = required - set(imported.columns)
            if missing:
                raise ValueError(
                    f"Missing required columns: {', '.join(sorted(missing))}"
                )
            cleaned = imported.dropna(subset=["text", "category"]).copy()
            cleaned["text"] = cleaned["text"].astype(str).str.strip()
            cleaned["category"] = cleaned["category"].astype(str).str.strip()
            cleaned = cleaned[
                (cleaned["text"] != "") & (cleaned["category"] != "")
            ].drop_duplicates(subset=["text", "category"])
            expected_categories = set(df["category"])
            imported_categories = set(cleaned["category"])
            unknown_categories = imported_categories - expected_categories
            missing_categories = expected_categories - imported_categories
            if unknown_categories or missing_categories:
                raise ValueError(
                    "The import must contain exactly the current synthetic "
                    f"categories. Unexpected: {sorted(unknown_categories)}; "
                    f"missing: {sorted(missing_categories)}."
                )
            if cleaned["category"].value_counts().min() < 2:
                raise ValueError(
                    "Every synthetic category needs at least two records for a "
                    "stratified split."
                )
            st.success(
                f"Validated {len(cleaned):,} usable records from "
                f"{len(imported):,} uploaded rows.",
                icon=":material/check_circle:",
            )
            st.caption(
                f"Duplicate or missing rows removed: {len(imported) - len(cleaned)}."
            )
            if st.button(
                "Save as synthetic demo data",
                icon=":material/save:",
                type="primary",
                key="save_synthetic_dataset",
            ):
                cleaned.to_csv(DATASETS["synthetic"]["path"], index=False)
                st.cache_resource.clear()
                st.success(
                    "Synthetic dataset replaced. Models will retrain on the next "
                    "evaluation or submission.",
                    icon=":material/check_circle:",
                )
        except (
            ValueError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as error:
            st.error(f"Dataset validation failed: {error}", icon=":material/error:")
else:
    st.info(
        "The CFPB sample is a separate financial-products taxonomy. "
        "It is not merged into or used to replace the synthetic e-commerce data.",
        icon=":material/info:",
    )

st.subheader("Export selected dataset")
export_name = (
    "complaintiq_cfpb_narrative_sample.csv"
    if dataset_key == "cfpb"
    else "complaintiq_synthetic_demo.csv"
)
st.download_button(
    "Download CSV",
    df.to_csv(index=False).encode("utf-8"),
    file_name=export_name,
    mime="text/csv",
    icon=":material/download:",
    key="download_selected_dataset",
)
