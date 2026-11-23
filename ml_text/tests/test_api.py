"""API test with a small model trained on a sample, so CI stays fast."""

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from imblearn.over_sampling import RandomOverSampler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

from src import api
from src.preprocessing import clean_text


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("models")
    df = pd.read_csv("data/emotion.csv").head(400)
    df["content"] = df["content"].astype(str).apply(clean_text)
    le = LabelEncoder()
    y = le.fit_transform(df["sentiment"])
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", max_features=100)
    x = vec.fit_transform(df["content"].values)
    x_res, y_res = RandomOverSampler(random_state=42).fit_resample(x, y)
    model = ExtraTreesClassifier(n_estimators=10, random_state=42)
    model.fit(x_res, y_res)
    joblib.dump(model, model_dir / "model.pkl")
    joblib.dump(vec, model_dir / "vectorizer.pkl")
    joblib.dump(le, model_dir / "label_encoder.pkl")

    api.MODEL_DIR = str(model_dir)
    api._predictor = None
    api._load_error = None
    api.LOG_PATH = str(model_dir / "predictions.jsonl")
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert len(r.json()["classes"]) > 0


def test_predict_returns_an_emotion(client):
    r = client.post("/predict", json={"text": "I am so happy today"})
    assert r.status_code == 200
    assert r.json()["emotion"] in client.get("/health").json()["classes"]


def test_predict_rejects_empty_text(client):
    r = client.post("/predict", json={"text": "   "})
    assert r.status_code in (422, 400)
