# Emotion Detection — MLOps Edition

A complete, working emotion detection system with **two trained
models** behind one app, built and documented the MLOps way:
versioned data, scripted training, recorded metrics, tests, and a
separate backend + frontend deployment.

| Part | Model | Task |
|---|---|---|
| Text emotion | ExtraTrees (TF-IDF), 20 trees | Sentence → 1 of 13 emotions |
| Face emotion | CNN (4 blocks, 48×48 grayscale) | Photo → face detection → 1 of 7 emotions |

**Stack:** FastAPI backend (port 8000) · React + Vite frontend
(port 5174) · scikit-learn · TensorFlow · YOLOv8n-face +
OpenCV Haar detection

**Live demo:** https://huggingface.co/spaces/Moiz095/emotion-detection-mlops
— open it in any browser and test both models (text + face),
no login needed. The live demo is a Gradio version of the same
trained models; the full FastAPI + React app is in this repo.

## Measured results — the honest version

| Test | Result |
|---|---|
| Text model, held-out test split (tweet-style data) | **79.13%** |
| Text model, fresh clean-English sentences (14, unseen) | **35.7%** |
| Face CNN alone, full RAF-DB test split (3,068 images) | **79.43%** |
| Face, full app path (detect + predict, 28 photos) | **53.6%** |

The models are strong on data that looks like their training data
and weaker on everyday input. Weak spots, measured not guessed:
text drops on clean English (it learned tweet-speak); the face
model is weakest on fear (F1 0.55) and disgust (F1 0.37), and the
app path loses accuracy at the detection/crop step. Per-class
scores live in `backend/models-live/metrics.json` and
`backend/models-face/face_metrics.json`.

## Run it

Two terminals — full guide in [RUN_GUIDE.md](RUN_GUIDE.md).

Terminal 1, in `backend/`:
```
pip install -r requirements.txt
pip install tensorflow-cpu
pip install -r ../face_emotion/requirements_face.txt
uvicorn main:app --reload --port 8000
```

Terminal 2, in `frontend/`:
```
npm install
npm run dev
```

Open http://127.0.0.1:5174 — two tabs: **Text Emotion** and
**Face Emotion**. Face photos are processed in memory and never
saved. No face found → the app says so; it never guesses.

## Project structure

```
backend/        FastAPI app: /predict (text), /predict-face (photo),
                trained models in models-live/ and models-face/
frontend/       React app (Text | Face tabs)
ml_text/        Text ML + MLOps: data + data card, training script,
                tests, Dockerfile, CI workflow, design + verification docs
face_emotion/   Face ML: detection (YOLO + Haar), CNN, training script,
                the RAF-DB dataset (data/rafdb/) + data card,
                Colab training notebook (documentation / backup route)
RUN_GUIDE.md    Step-by-step run instructions incl. troubleshooting
README_MLOPS.md How the MLOps loop is applied in this project
```

## Engineering notes (the interesting bugs)

- **TensorFlow and PyTorch cannot share one process** — both bundle
  LLVM and the server aborts when both load. YOLO detection
  therefore runs in a separate worker process (`yolo_worker.py`),
  with the photo passed in memory.
- **OpenCV 5 removed the Haar cascade.** Both requirements files
  pin OpenCV below 5; ultralytics pulls OpenCV 5 when installed
  on its own (fix steps are in RUN_GUIDE.md).
- Detection is YOLO-first with a two-pass Haar fallback, and every
  result reports which detector answered.

## Data

- Text: `ml_text/data/emotion.csv` — 40,000 labelled sentences,
  13 emotions (see `ml_text/data/DATA_CARD.md`).
- Face: RAF-DB (Li & Deng, 2017) basic part — 15,339 images,
  12,271 train / 3,068 test, included in `face_emotion/data/rafdb/`
  (see `face_emotion/data/DATA_CARD_RAFDB.md`). Academic use.

## Privacy

Predictions are logged with text length and the predicted emotion
only — never the raw text, never the photo.
