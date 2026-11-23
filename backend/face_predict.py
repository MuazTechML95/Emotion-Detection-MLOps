"""Face emotion prediction for the backend (self-contained).

Pipeline, same as face_emotion/predict_face.py on the ML side:
    photo bytes -> OpenCV decode -> Haar face detection ->
    crop largest face -> 48x48 grayscale -> CNN -> emotion.

The trained model is loaded lazily from models-face/ so the
text backend starts normally even when TensorFlow or the
face model is not installed yet. In that case the endpoint
returns a clear 503 message instead of crashing.

Face photos are processed in memory only. They are NOT saved
to disk and NOT written to the prediction log.
"""

import os

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACE_MODEL_PATH = os.environ.get(
    "FACE_MODEL_PATH", os.path.join(BASE_DIR, "models-face", "face_emotion_model.keras")
)
YOLO_WEIGHTS_PATH = os.environ.get(
    "YOLO_WEIGHTS_PATH", os.path.join(BASE_DIR, "models-face", "yolov8n-face.pt")
)
FACE_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

_face_model = None
_face_error = None
_yolo_failed = False


def face_status():
    """'ready', 'model_missing' or 'tensorflow_missing' (no load attempt)."""
    if _face_model is not None:
        return "ready"
    if not os.path.exists(FACE_MODEL_PATH):
        return "model_missing"
    try:
        import tensorflow  # noqa: F401
    except Exception:
        return "tensorflow_missing"
    return "ready" if _face_error is None else f"error: {_face_error}"


def load_face_model():
    """Load the Keras face model once. Returns (model, error)."""
    global _face_model, _face_error
    if _face_model is not None or _face_error is not None:
        return _face_model, _face_error
    if not os.path.exists(FACE_MODEL_PATH):
        _face_error = (
            "Face model not found at models-face/face_emotion_model.keras. "
            "Train it first (face_emotion/train_face.py or the Colab notebook)."
        )
        return None, _face_error
    try:
        from tensorflow import keras

        _face_model = keras.models.load_model(FACE_MODEL_PATH)
    except ImportError:
        _face_error = (
            "TensorFlow is not installed. The face endpoint needs it: "
            "pip install tensorflow-cpu (see face_emotion/requirements_face.txt)."
        )
    except Exception as exc:
        _face_error = f"Face model failed to load: {exc}"
    return _face_model, _face_error


def _detect_faces_yolo(image_bgr):
    """YOLOv8n-face detection (primary). Returns (boxes, 'yolo').

    Runs in a subprocess (yolo_worker.py) on purpose:
    TensorFlow and PyTorch both bundle LLVM and crash one
    process when loaded together (verified live 2026-11-22),
    so PyTorch never enters this server process. The photo
    is sent to the worker in memory (stdin), never saved.

    Raises if the weights or ultralytics are unavailable,
    so the caller can fall back to Haar.
    """
    global _yolo_failed
    if _yolo_failed:
        raise RuntimeError("YOLO unavailable (earlier worker failure)")
    if not os.path.exists(YOLO_WEIGHTS_PATH):
        _yolo_failed = True
        raise RuntimeError("yolov8n-face.pt not found in models-face/")
    import subprocess
    import sys

    import cv2

    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Could not encode image for the YOLO worker")
    worker = os.path.join(BASE_DIR, "yolo_worker.py")
    try:
        proc = subprocess.run(
            [sys.executable, worker, YOLO_WEIGHTS_PATH],
            input=encoded.tobytes(),
            capture_output=True,
            timeout=180,
        )
    except Exception as exc:
        _yolo_failed = True
        raise RuntimeError(f"YOLO worker failed to start: {exc}")
    if proc.returncode != 0:
        _yolo_failed = True
        raise RuntimeError(
            "YOLO worker error: " + proc.stderr.decode(errors="replace")[-300:]
        )
    import json as _json

    data = _json.loads(proc.stdout.decode().strip().splitlines()[-1])
    if "error" in data:
        raise RuntimeError(f"YOLO worker: {data['error']}")
    return [tuple(b) for b in data["boxes"]], "yolo"


def _detect_faces_haar(image_bgr):
    """OpenCV Haar detection. Returns (boxes, 'haar')."""
    import cv2

    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            "Haar detection needs OpenCV 4 (opencv-python-headless<5). "
            "OpenCV 5 removed CascadeClassifier."
        )
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    # Two passes: strict first; if nothing is found, a relaxed
    # pass. Tightly cropped face photos (like RAF-DB's aligned
    # 100x100 images) fail the strict pass - verified live
    # 2026-11-22 - but are found by the relaxed one.
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    if len(faces) == 0:
        faces = cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20)
        )
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces], "haar"


def _crop_and_prepare(image_bgr, box):
    """Crop one face, grayscale, 48x48, scale 0-1 -> (1, 48, 48, 1)."""
    import cv2

    x, y, w, h = box
    height, width = image_bgr.shape[:2]
    x, y = max(0, x), max(0, y)
    w, h = min(w, width - x), min(h, height - y)
    if w <= 0 or h <= 0:
        raise ValueError("Face box is outside the image.")
    face = image_bgr[y:y + h, x:x + w]
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48))
    array = resized.astype("float32") / 255.0
    return np.expand_dims(np.expand_dims(array, axis=-1), axis=0)


def predict_face_bytes(image_bytes):
    """Predict the emotion of the largest face in an uploaded photo.

    Returns a result dict. Raises ValueError for an unreadable
    image and RuntimeError when the model cannot be loaded.
    No face found is a normal result (emotion=None), never a
    guessed emotion.
    """
    import cv2

    model, error = load_face_model()
    if model is None:
        raise RuntimeError(error)
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this image. Please upload a JPG or PNG photo.")
    # Detection order (same design as face_emotion/detect.py):
    # YOLOv8n-face first - it finds far more faces than Haar
    # (measured 2026-11-22) - Haar two-pass as the fallback.
    # If YOLO runs but finds nothing, Haar still gets a try.
    boxes, detector = [], "haar"
    try:
        boxes, detector = _detect_faces_yolo(image)
    except Exception:
        boxes = []
    if not boxes:
        boxes, detector = _detect_faces_haar(image)
    if not boxes:
        return {
            "emotion": None,
            "confidence": None,
            "top3": [],
            "detector": detector,
            "faces_found": 0,
            "message": "No face found in this photo. Try a clearer, front-facing photo.",
        }
    faces = []
    for box in boxes:
        prepared = _crop_and_prepare(image, box)
        probabilities = model.predict(prepared, verbose=0)[0]
        best = int(probabilities.argmax())
        faces.append({
            "box": [int(v) for v in box],
            "emotion": FACE_LABELS[best],
            "confidence": float(probabilities[best]),
            "top3": [
                {"emotion": FACE_LABELS[i], "probability": float(probabilities[i])}
                for i in probabilities.argsort()[::-1][:3]
            ],
        })
    faces.sort(key=lambda f: f["box"][2] * f["box"][3], reverse=True)
    main_face = faces[0]
    return {
        "emotion": main_face["emotion"],
        "confidence": main_face["confidence"],
        "top3": main_face["top3"],
        "detector": detector,
        "faces_found": len(faces),
        "message": None,
    }
