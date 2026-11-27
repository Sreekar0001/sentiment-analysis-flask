# Sentiment Analysis of Social Media Content

Multi-class sentiment classifier for tweets/short text, served through a Flask web app for live predictions.

**Stack:** Python · scikit-learn (TF-IDF + Logistic Regression) · Flask · pytest

## Pipeline

1. **Preprocessing** (`preprocess.py`): lowercase, strip URLs and @mentions, keep hashtag words, remove non-letters, tokenize, remove stopwords (negations like *not* are kept).
2. **Features:** TF-IDF vectorization with unigrams + bigrams.
3. **Model:** Logistic Regression (class-balanced), trained with a stratified train/test split.
4. **Serving** (`app.py`): Flask UI + `/predict` JSON endpoint returning the label and per-class probabilities.

## Quick start

```bash
pip install -r requirements.txt
python train.py --data data/sample_tweets.csv   # trains and saves models/sentiment_model.joblib
python app.py                                   # open http://127.0.0.1:5000
```

API:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" -d '{"text": "I love this phone!"}'
```

## Training on a real dataset

`data/sample_tweets.csv` is a tiny hand-written sample (45 rows) so the project runs out of the box. Its accuracy is **not** representative. For meaningful results, train on a public labelled tweet dataset (for example Kaggle's Twitter Airline Sentiment or Sentiment140):

```bash
python train.py --data path/to/dataset.csv --text-col text --label-col airline_sentiment
```

Metrics from the latest run are saved to `models/metrics.json`.

### Results

| Dataset | Classes | Test accuracy |
|---------|---------|---------------|
| _add your dataset_ | positive / neutral / negative | _add measured accuracy_ |

## Tests

```bash
pytest -q
```

## Project structure

```
app.py            Flask app and /predict endpoint
train.py          Training and evaluation script
preprocess.py     Text cleaning pipeline
templates/        Web UI
data/             Sample dataset
tests/            Unit tests
```
