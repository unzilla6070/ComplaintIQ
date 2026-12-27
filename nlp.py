import re
from functools import lru_cache
from pathlib import Path
import pandas as pd
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from textblob import TextBlob

from dataset_config import DATASETS, department_for, dataset_details


DATASET = DATASETS["synthetic"]["path"]
CFPB_DATASET = DATASETS["cfpb"]["path"]
MODEL_DIR = DATASET.parent.parent / "models"

DEPARTMENTS = DATASETS["synthetic"]["departments"]

NEGATIONS = {"not", "no", "never", "cannot", "without", "n't"}
STOP = (set(ENGLISH_STOP_WORDS) - NEGATIONS)
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
_wordnet_available = None


@lru_cache(maxsize=100_000)
def _lemmatize(token: str) -> str:
    global _wordnet_available
    if _wordnet_available is False:
        return token
    try:
        result = lemmatizer.lemmatize(lemmatizer.lemmatize(token, "v"))
    except LookupError:
        _wordnet_available = False
        return token
    _wordnet_available = True
    return result


@lru_cache(maxsize=100_000)
def _stem(token: str) -> str:
    return stemmer.stem(token)


def preprocess(text: str) -> dict:
    text = str(text or "")
    clean = re.sub(r"[^a-z\s]", " ", text.lower().replace("n't", " not"))
    tokens = clean.split()
    filtered = [token for token in tokens if token not in STOP]
    lemmas = [_lemmatize(token) for token in filtered]
    wordnet = _wordnet_available is not False
    return {
        "clean": clean,
        "tokens": tokens,
        "filtered": filtered,
        "lemmas": lemmas,
        "stems": [_stem(token) for token in lemmas],
        "wordnet": wordnet,
    }


def normalize(text: str) -> str:
    return " ".join(preprocess(text)["stems"])


def validate_dataset(path: Path = DATASET) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path)
    required = {"text", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")
    raw_count = len(df)
    df = df.dropna(subset=["text", "category"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["category"] != "")].drop_duplicates(subset=["text", "category"])
    counts = df["category"].value_counts()
    if counts.empty or counts.min() < 2:
        raise ValueError("Every category needs at least 2 records for a stratified split.")
    stats = {
        "raw_count": raw_count,
        "usable_count": len(df),
        "removed_count": raw_count - len(df),
        "category_counts": counts.to_dict(),
    }
    return df, stats


def train(
    dataset_path=None,
    save_models: bool = False,
    dataset_key: str = "synthetic",
):
    details = dataset_details(dataset_key)
    if dataset_path is None:
        dataset_path = details["path"]
    df, stats = validate_dataset(dataset_path)
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25, random_state=42, stratify=df["category"]
    )
    models = {}
    metrics = {}
    algorithms = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Naive Bayes", MultinomialNB()),
    ]
    labels = sorted(df["category"].unique())
    for name, classifier in algorithms:
        model = Pipeline([
            ("tfidf", TfidfVectorizer(
                preprocessor=normalize,
                ngram_range=(1, 2),
                min_df=1,
                max_features=50_000,
                sublinear_tf=True,
            )),
            ("classifier", classifier),
        ])
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        report = classification_report(
            y_test, predictions, output_dict=True, zero_division=0, labels=labels
        )
        models[name] = model
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "report": report,
            "matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
            "labels": labels,
            "train_size": len(x_train),
            "test_size": len(x_test),
            "dataset_stats": stats,
            "dataset_key": dataset_key,
        }

    if save_models:
        import joblib
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            safe_name = re.sub(r"[^a-z0-9]+", "_", name.lower())
            joblib.dump(model, MODEL_DIR / f"{dataset_key}_{safe_name}.joblib")
    return models, metrics


def analyze(
    text: str,
    model: Pipeline,
    dataset_key: str = "synthetic",
) -> dict:
    if not str(text).strip():
        raise ValueError("Enter a complaint.")
    dataset_details(dataset_key)
    probabilities = model.predict_proba([text])[0]
    index = int(probabilities.argmax())
    predicted = str(model.classes_[index])
    confidence = float(probabilities[index])
    vector = model.named_steps["tfidf"].transform([text])
    known_features = int(vector.nnz) > 0
    uncertain = (not known_features) or (confidence < 0.35)
    category = "Manual Review" if uncertain else predicted
    steps = preprocess(text)

    blob = TextBlob(text)
    polarity = float(blob.sentiment.polarity)
    if polarity < -0.1:
        sentiment = "Negative"
    elif polarity > 0.1:
        sentiment = "Positive"
    else:
        sentiment = "Neutral"

    high_priority_words = r"\b(fraud|unauthorized|urgent|emergency|stolen|unsafe|hacked|breach)\b"
    if re.search(high_priority_words, text, re.I):
        priority = "High"
    elif sentiment == "Negative" or uncertain:
        priority = "Medium"
    else:
        priority = "Low"

    return {
        "category": category,
        "department": department_for(dataset_key, category),
        "confidence": confidence,
        "sentiment": sentiment,
        "polarity": polarity,
        "priority": priority,
        "steps": steps,
        "manual_review": uncertain,
    }
