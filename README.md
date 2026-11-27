# Sentiment Analysis of Social Media Content

Multi-class (positive / neutral / negative) tweet sentiment classifier, served through a Flask web app for live predictions.

**Stack:** Python · scikit-learn (TF-IDF + Logistic Regression) · Flask · pytest

## Results

Trained and evaluated on the [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) dataset (14,640 tweets, 80/20 stratified split, seed 42).

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| negative | 0.88 | 0.86 | 0.87 | 1835 |
| neutral | 0.62 | 0.65 | 0.64 | 620 |
| positive | 0.72 | 0.72 | 0.72 | 473 |

**Overall test accuracy: 79.5%** (macro F1 0.74). Hyperparameter tuning (C, class weights, Linear SVM) with 5-fold CV gave no meaningful gain (about 79.5% on the test set), so the simple model is kept. Neutral is the hardest class, which is typical for this dataset. Exact metrics are saved in `models/metrics.json`.

## Pipeline

1. **Preprocessing** (`preprocess.py`): lowercase, strip URLs and @mentions, keep hashtag words, remove non-letters, tokenize, remove stopwords (negations like *not* are kept).
2. **Features:** TF-IDF vectorization with unigrams + bigrams.
3. **Model:** Logistic Regression (class-balanced).
4. **Serving** (`app.py`): Flask UI + `/predict` JSON endpoint returning the label and per-class probabilities.

## Quick start

```bash
pip install -r requirements.txt
python train.py --data data/sample_tweets.csv   # trains a quick demo model
python app.py                                   # open http://127.0.0.1:5000
```

API:

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" -d '{"text": "I love this phone!"}'
```

## Reproducing the results

The airline dataset is licensed CC BY-NC-SA 4.0, so it is not redistributed in this repo. Download `Tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), place it at `data/raw/Tweets.csv` (git-ignored), then run:

```bash
python train.py --data data/raw/Tweets.csv --text-col text --label-col airline_sentiment
```

`data/sample_tweets.csv` is a tiny hand-written set (45 rows) included only so the app and tests run out of the box. Models trained on it are for demo purposes and are not representative.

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
data/             Demo sample dataset (real dataset goes in data/raw/)
tests/            Unit tests
models/           Saved model (git-ignored) and metrics.json
```
