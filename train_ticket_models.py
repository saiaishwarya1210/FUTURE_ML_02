import re
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_PATH = Path("data") / "customer_support_tickets.csv"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

PRIORITY_MAP = {
    "Critical": "High",
    "High": "High",
    "Medium": "Medium",
    "Low": "Low",
}


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [word for word in text.split() if word and word not in STOP_WORDS]
    return " ".join(words)


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["Ticket Subject", "Ticket Description", "Ticket Type", "Ticket Priority"]
    df = df[required].copy()
    df.dropna(subset=["Ticket Description", "Ticket Type", "Ticket Priority"], inplace=True)
    df["Ticket Priority"] = df["Ticket Priority"].map(PRIORITY_MAP).dropna()
    df.dropna(subset=["Ticket Priority"], inplace=True)
    df["combined_text"] = df["Ticket Subject"].fillna("") + " " + df["Ticket Description"].fillna("")
    df["clean_text"] = df["combined_text"].apply(clean_text)
    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(max_features=7000, ngram_range=(1, 2), stop_words="english"),
            ),
            (
                "clf",
                SGDClassifier(
                    loss="log_loss",
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_model(model, X_test, y_test, label: str) -> None:
    predictions = model.predict(X_test)
    print(f"\n=== {label} Evaluation ===")
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions, zero_division=0))
    cm = confusion_matrix(y_test, predictions, labels=model.classes_)
    cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)
    print("Confusion Matrix:\n")
    print(cm_df)


def main() -> None:
    df = load_data(DATA_PATH)
    print("Loaded dataset with shape:", df.shape)
    print("Ticket Type distribution:\n", df["Ticket Type"].value_counts(), "\n")
    print("Ticket Priority distribution:\n", df["Ticket Priority"].value_counts(), "\n")

    X = df["clean_text"]
    y_category = df["Ticket Type"]
    y_priority = df["Ticket Priority"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_category, test_size=0.2, random_state=42, stratify=y_category
    )
    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X, y_priority, test_size=0.2, random_state=42, stratify=y_priority
    )

    category_model = build_pipeline()
    category_model.fit(X_train, y_train)
    evaluate_model(category_model, X_test, y_test, "Ticket Category")

    priority_model = build_pipeline()
    priority_model.fit(X_train_p, y_train_p)
    evaluate_model(priority_model, X_test_p, y_test_p, "Ticket Priority")

    joblib.dump(category_model, MODEL_DIR / "category_model.pkl")
    joblib.dump(priority_model, MODEL_DIR / "priority_model.pkl")
    print(f"Saved models to {MODEL_DIR}")

    return category_model, priority_model


if __name__ == "__main__":
    main()
