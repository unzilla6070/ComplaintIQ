import streamlit as st

from dataset_config import DATASETS


st.title("About ComplaintIQ", icon=":material/info:")
st.write(
    "ComplaintIQ is a local university-level NLP application for complaint "
    "classification, department recommendations, and ticket tracking."
)

left, right = st.columns(2)
with left:
    st.subheader("System scope")
    st.markdown("""
- Preserves separate synthetic e-commerce and CFPB financial-product taxonomies
- Cleans complaint text, preserves negation, and applies lemmatization and stemming
- Uses unigram/bigram TF-IDF with Logistic Regression and Multinomial Naive Bayes
- Uses rule-based sentiment and priority indicators
- Stores tickets, dataset identity, status history, assignments, and notes in SQLite
- Includes a separate educational POS HMM matching the uploaded assignment
""")
with right:
    st.subheader("Model methodology")
    st.markdown("""
**Data split:** Stratified 75/25 test split with random seed 42.  
**Leakage control:** TF-IDF is fitted only on training records.  
**Metrics:** Accuracy, macro F1, weighted F1, classification report, and confusion matrix.  
**Confidence:** Heuristic and not calibrated. Low confidence or unknown features trigger manual review.
""")

st.subheader("Datasets and taxonomy boundaries")
for dataset_key in ("synthetic", "cfpb"):
    dataset = DATASETS[dataset_key]
    with st.container(border=True):
        st.markdown(f"**{dataset['label']}**")
        st.write(f"Taxonomy: {dataset['taxonomy']}.")
        st.write(f"Source: {dataset['source']}.")
        if dataset_key == "cfpb":
            st.markdown(
                f"[Official CFPB database]({dataset['official_url']}) · "
                f"[Public-domain dataset mirror]({dataset['source_url']})"
            )
            st.caption(
                f"The mirror snapshot contains {dataset['source_record_count']:,} "
                "source complaints; only a cleaned narrative sample is bundled here."
            )

st.info(
    "The selected dataset controls model training, evaluation, submission routing, "
    "and complaint analytics. CFPB Product labels and department recommendations "
    "are kept separate from the synthetic e-commerce classes.",
    icon=":material/dataset:",
)

st.subheader("Limitations")
st.markdown("""
- English-only and single-label classification
- The CFPB dataset is a historical public complaint sample, not a representative survey
- Sentiment and priority are approximate heuristics
- No authentication or external department dispatch
- Model probabilities are not calibrated real-world accuracy estimates
- CFPB taxonomy values reflect the historical product label on each complaint
""")

st.subheader("References")
st.markdown("""
- [NLTK](https://www.nltk.org/)
- [scikit-learn](https://scikit-learn.org/)
- [TextBlob](https://textblob.readthedocs.io/)
- [Streamlit](https://docs.streamlit.io/)
- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- [CFPB field reference](https://cfpb.github.io/api/ccdb/fields.html)
- [CFPB public-domain dataset mirror](https://huggingface.co/datasets/vivekkopthsd/cfpb-consumer-complaints)
""")
