"""FastAPI service for emotion prediction.

Run:
    uvicorn src.api:app --reload --port 8000

Docs: http://127.0.0.1:8000/docs
Health: http://127.0.0.1:8000/health
Predict: POST /predict  {"text": "I am so happy today"}
"""

import datetime
import json
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import EmotionPredictor

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.jsonl")

app = FastAPI(title="Emotion Detection API", version="1.0.0")
_predictor = None
_load_error = None


def get_predictor():
    global _predictor, _load_error
    if _predictor is None and _load_error is None:
        try:
            _predictor = EmotionPredictor(MODEL_DIR)
        except Exception as exc:  # model not trained yet
            _load_error = str(exc)
    return _predictor


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@app.get("/health")
def health():
    predictor = get_predictor()
    return {
        "status": "ok" if predictor is not None else "model_not_loaded",
        "model_dir": MODEL_DIR,
        "classes": predictor.classes if predictor else [],
        "load_error": _load_error,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty.")
    predictor = get_predictor()
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train first: python -m src.train",
        )
    result = predictor.predict(req.text)
    # Monitoring log: no raw user text, only length + prediction.
    try:
        os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "text_length": len(req.text),
                "emotion": result["emotion"],
                "confidence": result.get("confidence"),
            }) + "\n")
    except OSError:
        pass  # logging must never break a prediction
    return result
