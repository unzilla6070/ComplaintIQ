# ComplaintIQ

ComplaintIQ is a local university-level Streamlit application for complaint classification and routing. It includes separate synthetic e-commerce and real-world CFPB financial complaint datasets, plus an educational Hidden Markov Model demonstration based on the uploaded assignment.

## Features

- Complaint submission with title, NLP category prediction, department routing, sentiment, priority, and confidence
- Dashboard, complaint management, ticket tracking, analytics, dataset management, evaluation, reports, and HMM/POS education
- SQLite persistence with unique ticket IDs, status history, department assignments, and internal notes
- TF-IDF unigram/bigram features with Logistic Regression and Multinomial Naive Bayes
- Sidebar dataset selection for synthetic demo or real-world CFPB data; the taxonomies are never mixed
- Stratified train/test split, held-out metrics, confusion matrices, unknown-text and low-confidence handling
- CSV and PDF complaint reports

## Windows installation

From PowerShell in the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader wordnet omw-1.4
```

If Python 3.12 is unavailable, use a supported Python 3.10-3.12 interpreter in place of `py -3.12`.

## Initialize and run

```powershell
.\.venv\Scripts\python.exe make_dataset.py
.\.venv\Scripts\python.exe -c "import db; db.connect().close(); print('Database initialized')"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`.

## Model workflow

1. Validate the active CSV.
2. Stratified 75/25 split with random seed 42.
3. Clean text, preserve negation, remove stopwords, lemmatize and stem.
4. Fit TF-IDF unigram/bigram features on training records only.
5. Train Logistic Regression and Multinomial Naive Bayes.
6. Evaluate only on held-out test records.

Confidence is a classifier probability, not a calibrated confidence score or guaranteed performance metric. Unknown or low-confidence text is sent to Manual Review.

## Dataset selection and policy

Use the sidebar's **Complaint dataset** selector to choose **Synthetic Demo Data** or **Real-World CFPB Data**. The selection controls the model evaluation, complaint classifier, department mapping, management view, analytics, and reports. CFPB product labels remain in the CFPB financial taxonomy and are not mapped into e-commerce classes.

The CFPB sample contains 1,106 cleaned, non-empty complaint narratives across 12 CFPB Product labels. It is drawn from the CFPB public-domain dataset mirror, whose Parquet metadata reports 17,021,062 source rows. See [data/DATASET.md](data/DATASET.md) for source links, sample composition, preprocessing, and import restrictions. The public complaints are not a representative survey.

## HMM assignment module

The HMM page reproduces all three solved examples in `Assignment 2 – Part 3 Hidden Markov Model (Solved).pdf`, including the training corpora, probability matrices, sentence boundaries, 1/1000 zero-probability substitution, and Viterbi calculations. It is an independent POS-tagging lesson and is not used for complaint classification.

## Project structure

```text
app.py                 Streamlit entry point and navigation
app_pages/             Application modules
nlp.py                 Preprocessing, training, and inference
db.py                  SQLite schema and complaint operations
hmm.py                 HMM and Viterbi demonstration logic
reports.py             CSV/PDF report helpers
make_dataset.py        Reproducible synthetic dataset generator
data/complaints.csv    Synthetic e-commerce demo dataset
data/cfpb_complaints.csv  Sample of real CFPB complaint narratives
tests/test_core.py     Core logic and persistence tests
docs/                  Additional documentation
```

## Limitations

- English-only
- CFPB sample contains 1,106 selected narratives, not the entire 17-million-row source
- No authentication or external department dispatch
- Sentiment and priority are approximate heuristics
- No claim of real-world accuracy
- PDF report is a tabular summary and does not export chart images

## References

- [Streamlit documentation](https://docs.streamlit.io/)
- [scikit-learn](https://scikit-learn.org/)
- [NLTK](https://www.nltk.org/)
- [TextBlob](https://textblob.readthedocs.io/)
- [SQLite](https://www.sqlite.org/)
- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- [CFPB field reference](https://cfpb.github.io/api/ccdb/fields.html)
