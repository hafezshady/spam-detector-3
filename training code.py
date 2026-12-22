"""
Train a Spam/Ham text classifier.

Supported input files:
1. dataset/SMSSpamCollection  (UCI tab-separated file, no header)
2. dataset/spam.csv           (CSV with v1/v2, label/message, or similar columns)

Run:
    python train.py
"""
from pathlib import Path
import json
import re
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

def load_dataset():
    """Load either the original UCI TSV file or a common CSV variant."""
    tsv_path = DATA_DIR / "SMSSpamCollection"
    csv_path = DATA_DIR / "spam.csv"

    if tsv_path.exists():
        data = pd.read_csv(
            tsv_path, sep="\t", header=None,
            names=["label", "message"], encoding="utf-8"
        )
    elif csv_path.exists():
        # The common Kaggle file has v1/v2 columns and may contain extra columns.
        try:
            raw = pd.read_csv(csv_path, encoding="latin-1")
        except UnicodeDecodeError:
            raw = pd.read_csv(csv_path)

        normalized = {str(c).strip().lower(): c for c in raw.columns}
        if "label" in normalized and "message" in normalized:
            data = raw[[normalized["label"], normalized["message"]]].copy()
            data.columns = ["label", "message"]
        elif "v1" in normalized and "v2" in normalized:
            data = raw[[normalized["v1"], normalized["v2"]]].copy()
            data.columns = ["label", "message"]
        else:
            # Fallback: use the first two columns.
            if raw.shape[1] < 2:
                raise ValueError("CSV must contain at least two columns: label and message.")
            data = raw.iloc[:, :2].copy()
            data.columns = ["label", "message"]
    else:
        raise FileNotFoundError(
            "Dataset not found. Put UCI's tab-separated file at "
            "dataset/SMSSpamCollection or a CSV at dataset/spam.csv."
        )

    data = data.dropna(subset=["label", "message"]).copy()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["label"].isin(["ham", "spam"])]
    data = data[data["message"].str.len() > 0]
    data = data.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)

    if data.empty:
        raise ValueError("No valid ham/spam rows found. Labels must be 'ham' or 'spam'.")
    if data["label"].nunique() != 2:
        raise ValueError("Dataset must contain both classes: ham and spam.")
    return data

def clean_text(text):
    """Basic, consistent text cleaning used before TF-IDF."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b\S+@\S+\.\S+\b", " EMAIL ", text)
    text = re.sub(r"\d+", " NUMBER ", text)
    text = re.sub(r"[^a-zA-Z_ ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def main():
    data = load_dataset()
    data["clean_message"] = data["message"].apply(clean_text)

    print("\nDataset preview:")
    print(data.head())
    print("\nClass counts:")
    print(data["label"].value_counts())
    print(f"\nTotal messages: {len(data)}")

    # EDA chart
    plt.figure(figsize=(6, 4))
    sns.countplot(data=data, x="label", order=["ham", "spam"])
    plt.title("Ham vs Spam Message Counts")
    plt.xlabel("Message category")
    plt.ylabel("Number of messages")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "class_distribution.png", dpi=150)
    plt.close()

    X = data["clean_message"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # The vectorizer is fitted only on training text (prevents test-data leakage).
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )),
        ("classifier", MultinomialNB(alpha=0.5))
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "spam_precision": float(precision_score(
            y_test, predictions, pos_label="spam", zero_division=0
        )),
        "spam_recall": float(recall_score(
            y_test, predictions, pos_label="spam", zero_division=0
        )),
        "spam_f1": float(f1_score(
            y_test, predictions, pos_label="spam", zero_division=0
        )),
        "test_samples": int(len(y_test)),
        "training_samples": int(len(y_train))
    }

    print("\nEvaluation metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}" if isinstance(value, float) else f"{name}: {value}")

    print("\nClassification report:")
    print(classification_report(y_test, predictions, labels=["ham", "spam"], zero_division=0))

    cm = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    joblib.dump(pipeline, MODEL_DIR / "spam_classifier.pkl")
    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print(f"\nSaved model to: {MODEL_DIR / 'spam_classifier.pkl'}")
    print(f"Saved metrics to: {MODEL_DIR / 'metrics.json'}")

    # A few sample predictions
    examples = [
        "Hey, are we still meeting for lunch tomorrow?",
        "Congratulations! You have won a free prize. Click now!"
    ]
    print("\nExample predictions:")
    for message in examples:
        cleaned = clean_text(message)
        result = pipeline.predict([cleaned])[0]
        print(f"{result.upper():4} | {message}")

if __name__ == "__main__":
    main()
