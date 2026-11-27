"""Flask app serving real-time sentiment predictions."""
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from preprocess import preprocess

MODEL_PATH = Path("models/sentiment_model.joblib")
app = Flask(__name__)
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found. Run `python train.py` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or request.form.get("text") or "").strip()
    if not text:
        return jsonify(error="Please provide some text."), 400
    if len(text) > 1000:
        return jsonify(error="Text too long (max 1000 characters)."), 400
    try:
        model = get_model()
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 503
    clean = preprocess(text)
    probs = model.predict_proba([clean])[0]
    scores = {c: round(float(p), 4) for c, p in zip(model.classes_, probs)}
    label = max(scores, key=scores.get)
    return jsonify(label=label, confidence=scores[label], scores=scores)


if __name__ == "__main__":
    app.run(debug=False)
