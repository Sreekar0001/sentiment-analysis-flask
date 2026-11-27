"""Train a TF-IDF + Logistic Regression sentiment classifier.

Usage:
    python train.py --data data/sample_tweets.csv
    python train.py --data path/to/your_dataset.csv --text-col text --label-col sentiment
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import preprocess

MODEL_PATH = Path("models/sentiment_model.joblib")
METRICS_PATH = Path("models/metrics.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sample_tweets.csv")
    p.add_argument("--text-col", default="text")
    p.add_argument("--label-col", default="sentiment")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    df = pd.read_csv(a.data).dropna(subset=[a.text_col, a.label_col])
    X = df[a.text_col].map(preprocess)
    y = df[a.label_col].astype(str).str.lower()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=a.test_size, random_state=a.seed, stratify=y
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)

    print(classification_report(y_te, pred, zero_division=0))
    print(f"Test accuracy: {acc:.4f}  (train={len(X_tr)}, test={len(X_te)})")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(
        {"accuracy": round(acc, 4), "n_train": len(X_tr), "n_test": len(X_te), "data": a.data}, indent=2))
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
