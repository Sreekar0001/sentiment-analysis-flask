import json

import pytest

from preprocess import clean_text, preprocess


def test_clean_text_strips_urls_mentions_and_symbols():
    out = clean_text("Loving it!! @user https://t.co/abc #Great 😀")
    assert "http" not in out and "@" not in out and "great" in out


def test_preprocess_removes_stopwords_but_keeps_negation():
    out = preprocess("This is not a good phone")
    assert "not" in out.split() and "good" in out.split() and "this" not in out.split()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    import app as app_module
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    X = ["love great happy", "hate awful terrible", "meeting tomorrow noon"] * 3
    y = ["positive", "negative", "neutral"] * 3
    app_module._model = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500))]).fit(X, y)
    return app_module.app.test_client()


def test_predict_ok(client):
    r = client.post("/predict", json={"text": "I love this, so great"})
    data = json.loads(r.data)
    assert r.status_code == 200 and data["label"] == "positive"
    assert abs(sum(data["scores"].values()) - 1) < 1e-3


def test_predict_rejects_empty(client):
    assert client.post("/predict", json={"text": "  "}).status_code == 400


def test_predict_rejects_too_long(client):
    assert client.post("/predict", json={"text": "a" * 1001}).status_code == 400
