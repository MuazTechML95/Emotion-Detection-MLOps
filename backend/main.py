"""Emotion Detection - BACKEND ONLY (FastAPI).

This backend does NOT serve the frontend. The frontend lives in
the separate ../frontend/ folder and runs on its own server.
The browser calls this backend from a different origin, so CORS
is enabled for local development. For a public deployment,
restrict allow_origins to your real frontend domain.

Run (Windows PowerShell, from this backend/ folder):
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000

Then check:
    Health:  GET  http://127.0.0.1:8000/health
    Docs:    http://127.0.0.1:8000/docs
    Predict: POST http://127.0.0.1:8000/predict
             Body: {"text": "I am so happy today"}
    Face:    POST http://127.0.0.1:8000/predict-face
             Form file upload: one photo (JPG/PNG, max 8 MB).
             Needs the trained face model in models-face/ and
             TensorFlow installed (pip install tensorflow-cpu).

The web page itself is a React app that runs separately
with npm run dev, see ../frontend/ and ../RUN_GUIDE.md.
Open http://127.0.0.1:5174 after both servers are running.
"""

import datetime
import json
import os
import re

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "models-live"))
LOG_PATH = os.environ.get("PREDICTION_LOG", os.path.join(BASE_DIR, "logs", "predictions.jsonl"))

_PUNCTUATION = re.escape("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~""")


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"http\S+\s*", " ", text)
    text = re.sub("RT|cc", " ", text)
    text = re.sub(r"#\S+", "", text)
    text = re.sub(r"@\S+", "  ", text)
    text = re.sub("[%s]" % _PUNCTUATION, " ", text)
    text = re.sub(r"[^\x00-\x7f]", r" ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


app = FastAPI(title="Emotion Detection Backend", version="2.1.0")

# CORS: required because the frontend runs on a different port
# (5174) than this backend (8000). Without this, the browser
# blocks the frontend's calls to /predict.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local development only; restrict in production
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_model = None
_vectorizer = None
_label_encoder = None
_load_error = None


def load_model():
    global _model, _vectorizer, _label_encoder, _load_error
    if _model is None and _load_error is None:
        try:
            _model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
            _vectorizer = joblib.load(os.path.join(MODEL_DIR, "vectorizer.pkl"))
            _label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
        except Exception as exc:
            _load_error = str(exc)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


@app.get("/")
def home():
    return {
        "service": "Emotion Detection Backend",
        "version": "2.1.0",
        "status": "backend only - frontend runs separately",
        "frontend_url": "http://127.0.0.1:5174",
        "endpoints": ["/health", "/predict", "/predict-face", "/docs"],
    }


@app.get("/health")
def health():
    load_model()
    from face_predict import face_status

    return {
        "status": "ok" if _model is not None else "model_not_loaded",
        "model_dir": MODEL_DIR,
        "classes": list(_label_encoder.classes_) if _label_encoder is not None else [],
        "load_error": _load_error,
        "face_model": face_status(),
        "face_classes": ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"],
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty.")
    load_model()
    if _model is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {_load_error}")
    cleaned = clean_text(req.text)
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Text became empty after cleaning. Please type words, not only punctuation.",
        )
    features = _vectorizer.transform([cleaned])
    emotion = str(_label_encoder.inverse_transform(_model.predict(features))[0])
    top = []
    confidence = None
    if hasattr(_model, "predict_proba"):
        proba = _model.predict_proba(features)[0]
        order = proba.argsort()[::-1][:3]
        top = [
            {"emotion": str(_label_encoder.classes_[i]), "probability": float(proba[i])}
            for i in order
        ]
        confidence = top[0]["probability"] if top else None
    result = {"emotion": emotion, "confidence": confidence, "top3": top}
    # Monitoring log: length + prediction only, never the raw user text.
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "text_length": len(req.text),
                "emotion": emotion,
                "confidence": confidence,
            }) + "\n")
    except OSError:
        pass
    return result


@app.post("/predict-face")
async def predict_face(file: UploadFile = File(...)):
    """Face emotion from an uploaded photo (separate from text /predict).

    The photo is processed in memory and never saved. If no face
    is found, the result has emotion=null and a clear message -
    it never guesses an emotion.
    """
    from face_predict import predict_face_bytes

    data = await file.read()
    if not data:
        raise HTTPException(status_code=422, detail="Empty file uploaded.")
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Photo is too large (max 8 MB).")
    try:
        result = predict_face_bytes(data)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    # Monitoring log: prediction only, never the photo itself.
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps({
                "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "kind": "face",
                "emotion": result["emotion"],
                "confidence": result["confidence"],
                "detector": result["detector"],
                "faces_found": result["faces_found"],
            }) + "\n")
    except OSError:
        pass
    return result
