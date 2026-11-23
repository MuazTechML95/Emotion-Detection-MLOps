# Face Emotion (Computer Vision) — middle-level plan

This is an ADD-ON to the text Emotion Detection project.
The text model stays exactly as it is. Face emotion is a
separate tab and a separate backend endpoint.

## Pipeline (3 clear steps, nothing hidden)

1. Detect the face in the photo.
   Tool: YOLOv8n-face (ultralytics, pretrained, small),
   run in a separate process (yolo_worker.py) because
   TensorFlow and PyTorch crash one process when loaded
   together (LLVM conflict, verified 2026-11-22).
   Fallback, clearly reported in every result: OpenCV
   Haar cascade (two passes, strict then relaxed).
2. Crop the face, convert to grayscale, resize to 48x48.
   This matches the training format exactly.
3. Classify the cropped face into 7 emotions with a CNN.
   Classes: angry, disgust, fear, happy, sad, surprise, neutral.

STATUS (2026-11-22): TRAINED AND INTEGRATED.
The CNN was trained on RAF-DB (22 epochs, early stopping)
and measured on the full test split (3,068 images):
**test accuracy 0.7943**. Per-class scores are in
backend/models-face/face_metrics.json - weakest class is
disgust (F1 0.37, only 160 test images), strongest is
happy (F1 0.91). The trained model runs in the app:
Face Emotion tab in the frontend, POST /predict-face in
the backend, model files in backend/models-face/.

Text emotion (13 classes) and face emotion (7 classes) are
NOT merged. They are shown separately, because they come
from different models and different data.

## Dataset — RAF-DB (current, switched 2026-11-18)

History, honestly: the face part first used FER2013, then
FERPlus (same 2013 photos, corrected 2016 labels). The user
rejected FERPlus because the photos were still from 2013 —
half new, half old. Final choice: RAF-DB, fully new.

RAF-DB facts (checked):
- Real-world Affective Faces Database, Li & Deng, 2017.
- Basic single-label part: 15,339 colour photos, 100x100,
  collected from the internet, each labelled by about
  40 annotators. Split: 12,271 train + 3,068 test.
- Download (Kaggle, free account needed):
  https://www.kaggle.com/datasets/shuvoalok/raf-db-dataset
- The download comes as folders: train/ and test/, each
  with one subfolder per emotion. Subfolder names can be
  emotion names (happy, angry, ...) or RAF-DB numbers.

LABEL WARNING — RAF-DB numbers are NOT in FER2013 order:
  1 surprise, 2 fear, 3 disgust, 4 happiness, 5 sadness,
  6 anger, 7 neutral.
This project's label order is unchanged everywhere:
  0 angry, 1 disgust, 2 fear, 3 happy, 4 sad, 5 surprise,
  6 neutral. train_face.py maps between the two and prints
  per-class counts so a wrong mapping is visible at once.
  Known RAF-DB totals to compare against: surprise 1619,
  fear 355, disgust 877, happiness 5957, sadness 2460,
  anger 867, neutral 3204.

Photos are converted to 48x48 grayscale on load, so the
trained model matches the app's prediction pipeline
(detect.py also produces a 48x48 grayscale crop).

The dataset is INCLUDED in this package at
face_emotion/data/rafdb/ (see data/DATA_CARD_RAFDB.md),
so no download is needed to retrain. It was downloaded
from the Kaggle dataset's public Hugging Face mirror
(elipaluma/RAF-DB_Kaggle) and verified against the
published RAF-DB counts (table in the data card).

Training was done by Muse on 2026-11-22 (the user's
earlier Colab plan was replaced by his order to complete
everything himself). The Colab notebook
(face_rafdb_colab_training.ipynb) is kept in this folder
as documentation of the training method and as a backup
retraining route - running it is NOT required, the
trained model is already in the package.

The FERPlus loader is still in train_face.py as an option
(--dataset ferplus) but it is NOT the current dataset.

## Code level

Middle level, on purpose:
- No one-line pretrained library call that hides everything.
- No research-level transformer or custom YOLO training.
- Plain functions: detect_faces(), crop_and_prepare(),
  build_cnn(), train(), predict_face().
- Every step can be read, tested, and explained in a viva.

## Files

- face_emotion/detect.py — YOLO face detection + Haar fallback
- face_emotion/yolo_worker.py — YOLO in a separate process
  (TensorFlow/PyTorch LLVM conflict, see above)
- face_emotion/yolov8n-face.pt — YOLOv8n-face weights (6 MB)
- face_emotion/emotion_cnn.py — CNN architecture (48x48, 7 classes)
- face_emotion/train_face.py — RAF-DB folders -> train -> save model (FERPlus kept as --dataset option)
- face_emotion/predict_face.py — image -> face -> emotion
- face_emotion/face_rafdb_colab_training.ipynb — training
  notebook (documentation / backup route, not required)
- face_emotion/data/rafdb/ — the RAF-DB dataset itself
- backend: main.py POST /predict-face + face_predict.py +
  yolo_worker.py, model in backend/models-face/

## Privacy

Face photos are used only for the prediction in that request.
They are NOT saved to logs, NOT saved to disk by the backend,
and the text prediction log already stores no raw user text.
