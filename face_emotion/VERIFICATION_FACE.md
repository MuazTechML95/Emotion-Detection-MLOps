# Face module verification — honest status

## FINAL — 2026-11-22: face model TRAINED, integrated, verified end to end

- Dataset downloaded by Muse from the Kaggle dataset's
  public Hugging Face mirror (elipaluma/RAF-DB_Kaggle;
  Kaggle itself needs a login). Verified three ways:
  15,339 images; per-class train/test counts match the
  published RAF-DB partition exactly; sample photos
  visually checked against their labels. Dataset is
  included in the package (data/rafdb/ + data card).
- Training ran on this machine (TensorFlow CPU): 22
  epochs total with early stopping (run split by a VM
  restart after epoch 9, resumed from checkpoint - the
  resumed checkpoint re-measured 0.7692, matching the
  epoch-9 log exactly).
- MEASURED RESULT: test accuracy 0.7943 on the full
  3,068-image RAF-DB test split. Per-class F1: happy
  0.91, surprise 0.78, neutral 0.78, sad 0.71, angry
  0.68, fear 0.55, disgust 0.37 (weakest - smallest
  classes, as the data card predicts). Full metrics in
  backend/models-face/face_metrics.json.
- Detection measured on the first 150 RAF-DB test
  images: YOLOv8n-face 67.3% (101/150), Haar two-pass
  49.3% (74/150). These are tightly cropped aligned
  faces, the hardest case; normal photos are easier
  for YOLO (it found a 16x20 px face in a 150x150
  full-body photo). The endpoint tries YOLO first,
  then Haar, and reports which detector answered.
- REAL BUG found and fixed during integration:
  TensorFlow + PyTorch in one process abort with an
  LLVM CommandLine error. YOLO now runs in a subprocess
  (yolo_worker.py) in BOTH the backend and the ML-side
  detect.py. Verified: server stays alive across mixed
  text+face requests.
- End-to-end tests with the TRAINED model (live server):
  happy test photo -> happy 0.69 (correct); angry photo
  Haar had missed -> YOLO found the face, model said
  neutral 0.85 (a real model error, reported as-is);
  user profile photo -> YOLO found the tiny face, happy
  0.41; blank image -> emotion null, "No face found";
  non-image file -> clean 422. Text /predict unchanged.
  API-path sample (2 photos per class): 9/14 correct -
  small sample only; the headline number is the full
  test-split accuracy above.
- Frontend: React build passes; dev server serves the
  page with the Face Emotion tab; tab calls
  /predict-face with FormData and shows detector +
  faces found + top-3 bars.
- KNOWN LIMITS, not hidden: disgust/fear are weak
  classes; some tightly cropped or side faces are found
  by neither detector (~1 in 5 of the aligned test
  crops); YOLO adds a few seconds per face request
  because the worker loads per call.

## Update 2026-11-18 (later) — dataset switched FERPlus -> RAF-DB

- User rejected FERPlus (photos still 2013) and chose
  RAF-DB: fully new photos and labels (2017).
- RAF-DB label coding verified from published sources:
  1 surprise, 2 fear, 3 disgust, 4 happiness, 5 sadness,
  6 anger, 7 neutral. Kaggle source verified:
  shuvoalok/raf-db-dataset, 15,339 basic images.
- train_face.py now loads RAF-DB folders by default
  (emotion name OR number subfolders, train/test split
  from folder names, 48x48 grayscale conversion).
  FERPlus loader kept as --dataset ferplus option.
- Fixture tests PASSED here (synthetic folder trees with
  real JPG files written by OpenCV):
  numeric folders 1/4/7 train and 6/3 test mapped to
  surprise/happy/neutral and angry/disgust correctly;
  named folders (happy/Sad, fear/neutral, mixed case)
  mapped correctly; image shape (n,48,48,1) in 0-1;
  a dataset with no split folders fell back to a
  stratified 80/20 split and reported that honestly;
  an empty folder raised a clear error.
- py_compile OK for all face_emotion/*.py.
- Colab notebook regenerated for RAF-DB with the user's
  Drive workflow (mount Drive, auto-find dataset, save
  model into Drive face_emotion_output). 17 cells, all
  code cells compile.
- Still NOT done: RAF-DB training itself (user downloads
  the dataset to his Drive and runs the notebook on
  Colab GPU). No face accuracy is claimed.

## Update 2026-11-18 — dataset switched FER2013 -> FERPlus

- User decision: keep the same images, use the corrected
  FERPlus labels (Microsoft 2016, 10 annotators per image).
- train_face.py rewritten: labels now come from the
  majority vote in fer2013new.csv; the project keeps its
  7 classes; rows whose majority is contempt, unknown or
  NF are dropped and counted in face_metrics.json.
- Fixture tests PASSED here (synthetic 7-row pair of CSVs):
  majority vote + label mapping correct (a row relabelled
  angry->happy by the votes came out happy), drops counted
  {contempt 1, unknown 1, NF 1}, labels-changed count
  correct, train/test split correct, image shape
  (n,48,48,1) in 0-1.
- Alignment guard PASSED: a label file whose Usage column
  does not line up row by row raises a clear error instead
  of training on wrong labels. A label file missing a vote
  column also raises a clear error.
- py_compile OK for all face_emotion/*.py after the rewrite.
- Still NOT done: FERPlus training itself (needs the
  Kaggle download + Colab run by the user). No face
  accuracy is claimed.

## Verified here (2026-10-27)

- py_compile OK for all face_emotion/*.py files.
- OpenCV install: first attempt failed in this VM with
  "No space left on device" because pip used /tmp (512 MB
  tmpfs) for the large torch wheel. Workaround that works:
  TMPDIR=~/workspace/.tmp_pip pip install ...
  With that, opencv-python-headless installed.
- BUG FOUND AND FIXED by testing (not hidden):
  OpenCV 5.0 removed CascadeClassifier and haarcascade
  XML files, so the original Haar fallback crashed with
  AttributeError. Fix: detect.py now raises a clear
  RuntimeError if CascadeClassifier is missing, and
  requirements_face.txt pins opencv-python-headless>=4.8,<5.
  After downgrading to OpenCV 4.14.0, tests passed:
  - blank 200x200 image -> boxes [], detector haar, no crash
  - crop_and_prepare (10,10,50,50) on 100x100 image ->
    shape (1,48,48,1), values 0-1, as required by the CNN
  - box outside image -> clear ValueError, not a silent
    wrong crop
- YOLO install in this VM: ultralytics + torch download
  was blocked by the same /tmp space issue. YOLO code is
  written and syntax-checked, but YOLO detection itself
  is NOT yet verified here. It will be verified on the
  user's PC / Colab, where /tmp is not limited, or after
  a TMPDIR install of torch. Haar fallback is the verified
  path here; YOLO is the primary path in code, with
  fallback clearly logged when it is unavailable.

## NOT yet verified / NOT claimed

- FERPlus training: images are Kaggle-only (FER2013
  download, needs a Kaggle login); labels come from
  fer2013new.csv in the Microsoft FERPlus GitHub repo.
  No trained face model is included.
- Face emotion accuracy: no number is claimed until
  training on FERPlus is actually run and evaluated.
- Frontend Face tab and backend /predict-face endpoint:
  not yet built. They will be added only after the face
  model is trained and verified, so no untested UI is
  shipped as if it worked.
- Text model: already verified separately (see
  ml_text/VERIFICATION.md and backend health/predict
  tests in earlier deliveries).
