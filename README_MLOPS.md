# Emotion Detection — Complete, with MLOps throughout

Standing rule for this project (user, 2026-10-27):
save everything to Drive, and use MLOps in the middle
of every step — not only at deployment.

## What is in this package

- backend/ — FastAPI backend only (port 8000), small live
  text model in backend/models-live/ (ExtraTrees 20 trees,
  accuracy 0.7913, 34 MB). Text /predict and /health.
- frontend/ — React (Vite) 3D animated web page only
  (port 5174, runs with npm run dev, same as the FYP),
  calls the backend. No model in the frontend.
- ml_text/ — ML + MLOps for TEXT emotion:
  src/train.py, src/predict.py, src/preprocessing.py,
  src/api.py, src/monitor.py, tests (6 passed),
  data/emotion.csv + DATA_CARD.md, dvc.yaml,
  Dockerfile, .github/workflows/ci.yml,
  MLOPS_DESIGN.md, VERIFICATION.md.
  Full 100-tree model was 0.7941 and 906 MB — NOT in
  this package, train it once with ml_text/src/train.py.
- face_emotion/ — ML + MLOps for FACE emotion (add-on):
  detect.py (YOLO first, Haar fallback),
  emotion_cnn.py (RAF-DB CNN, 48x48, 7 classes),
  train_face.py, predict_face.py, requirements_face.txt,
  README_FACE.md, VERIFICATION_FACE.md, the RAF-DB
  dataset itself (data/rafdb/) and the Colab notebook.
  Face model IS trained (2026-11-22): test accuracy
  0.7943 on the full RAF-DB test split. The app copy of
  the model lives in backend/models-face/.

## MLOps loop, used in the middle (not just at the end)

1. Data versioned: text data card + dvc.yaml; face data
   is RAF-DB, included in the package with its own data
   card, label order and counts verified against the
   published partition, not guessed.
2. Training is a script, not notebook clicks:
   text: ml_text/src/train.py; face: face_emotion/train_face.py.
3. Every run records metrics: text metrics.json (0.7913 live,
   0.7941 full); face face_metrics.json (0.7943 test).
4. Models are versioned packages (model + vectorizer +
   label encoder together), never a single stray file.
5. Tests run before deployment: text tests 6 passed;
   face detect+crop tests passed (see VERIFICATION_FACE.md).
6. Deployment is separate backend + frontend, with CORS,
   so each part can be checked alone.
7. Monitoring: backend logs predictions (length + emotion
   only, no raw text, no face photo saved).
8. Retrain loop: replace the model files, push, redeploy.

## Run text version (two terminals)

Terminal 1, in backend/:
    pip install -r requirements.txt
    uvicorn main:app --reload --port 8000
Terminal 2, in frontend/:
    npm install   (first time only)
    npm run dev
Open: http://127.0.0.1:5174
    (5174 is this project's own port, set in
     frontend/vite.config.js — 5173 belongs to TilawatQari)

## Face version — status (completed 2026-11-22)

Face model trained on RAF-DB and integrated:
- CNN, 22 epochs (early stopping), test accuracy 0.7943
  on all 3,068 test images; per-class scores in
  backend/models-face/face_metrics.json (weakest:
  disgust F1 0.37; strongest: happy F1 0.91).
- App: Face Emotion tab in the frontend, POST
  /predict-face in the backend. Detection: YOLOv8n-face
  first (subprocess - TensorFlow and PyTorch crash one
  process together, verified), Haar two-pass fallback.
  Detection measured on 150 RAF-DB test images: YOLO
  67.3%, Haar 49.3% - the endpoint tries both.
- End-to-end verified live with the trained model
  (see face_emotion/VERIFICATION_FACE.md).
