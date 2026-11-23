# Run this project — backend + React frontend, SEPARATE

Two servers, two terminals. Both must be running at the
same time. This is the same pattern as the FYP:
backend with uvicorn, frontend with npm run dev.

```
project/
├── backend/    → FastAPI + model (port 8000)
└── frontend/   → React web page only, no model (port 5174)
```

## Terminal 1: Backend

Open PowerShell inside the `backend/` folder.

```powershell
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Keep this terminal open. You should see:
`Uvicorn running on http://127.0.0.1:8000`

Check it alone (no frontend needed):
- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/docs

## Terminal 2: Frontend (React)

Open a SECOND PowerShell inside the `frontend/` folder.

First time only (downloads the packages once):

```powershell
npm install
```

Then every time:

```powershell
npm run dev
```

Keep this terminal open too. Open the web page:
- http://127.0.0.1:5174

Type a sentence, click "Predict emotion". The page calls
`http://127.0.0.1:8000/predict` on the backend and shows
the emotion, the emoji, and the top-3 bars.

## Face Emotion tab

The page has two tabs: "Text Emotion" and "Face Emotion".
For the face tab, extra installs are needed in the
backend terminal (TensorFlow runs the face CNN, and the
face requirements file pins OpenCV below 5 - installing
ultralytics alone would upgrade OpenCV to 5 and break
the Haar fallback, so use the file):

```powershell
pip install tensorflow-cpu
pip install -r ../face_emotion/requirements_face.txt
```

Then restart the backend. In the Face Emotion tab, choose
a photo with one clear, front-facing face and click
"Predict face emotion". The photo is processed in memory
and never saved. If no face is found, the page says so -
it never guesses an emotion.

Face model: `backend/models-face/face_emotion_model.keras`
(CNN trained on RAF-DB, 7 emotions) with the YOLOv8n-face
detector (`backend/models-face/yolov8n-face.pt`) and an
OpenCV Haar fallback. The text model and the face model
are separate on purpose: text has 13 emotions, face has 7.

The frontend port is 5174, not 5173 — 5173 is used by
the TilawatQari frontend on this PC, so this project
has its own port set in frontend/vite.config.js.

## Do NOT do this

- Do NOT open frontend/index.html by double-clicking it.
  It is a React app now — it only runs through
  `npm run dev`.
- Do NOT run only one terminal and expect the other half
  to work. Backend alone = API only, no web page.
  Frontend alone = web page only, "Backend: NOT running".

## Stop both apps

In each terminal, press Ctrl + C.

## If something fails

1. Backend terminal: is uvicorn still running, no error?
2. Frontend terminal: is `npm run dev` still running?
   First run after download needs `npm install` once.
3. Page says "Backend: NOT running"? Start Terminal 1.
4. Frontend port busy? Change the port in
   frontend/vite.config.js, then run `npm run dev` again.
5. Face tab says "Haar detection needs OpenCV 4"?
   An OpenCV 5 got installed (ultralytics pulls it in
   when installed on its own). Fix in the backend
   terminal, then restart the backend:

   ```powershell
   pip uninstall -y opencv-python opencv-python-headless
   pip install "opencv-python>=4.8,<5" "opencv-python-headless>=4.8,<5"
   python -c "import cv2; print(cv2.__version__)"
   ```

   The version must print 4.x (for example 4.14.0).

## Models

Text model, in `backend/models-live/`:
ExtraTrees 20 trees, accuracy 0.7913, 34 MB.
Full 100-tree model was 0.7941 and 906 MB.
Known weakness: "I feel sad and lonely" predicts worry,
with sadness second. That is a dataset weakness, not hidden.

Face model, in `backend/models-face/`:
CNN (4 blocks, 48x48 grayscale) trained on RAF-DB.
Accuracy and per-class scores are in
`backend/models-face/face_metrics.json` - the numbers
there are the measured ones from the training run.
The RAF-DB dataset itself is included in the package at
`face_emotion/data/rafdb/` (15,339 images), so the face
model can be retrained any time with
`face_emotion/train_face.py`.
