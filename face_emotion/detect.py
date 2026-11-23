"""Face detection: YOLOv8n-face first, Haar fallback second.

Middle-level, explicit logic:
- Try YOLO (ultralytics). If the YOLO model is missing or
  ultralytics is not installed, fall back to OpenCV Haar.
- Never silently pretend YOLO ran when it did not: the
  returned detector name tells the caller which one ran.
- Output is always a list of boxes: (x, y, width, height)
  in pixels, in the original image coordinates.
"""

import cv2
import numpy as np


def detect_with_haar(image_bgr):
    """OpenCV Haar cascade. Returns (boxes, 'haar').

    NOTE (verified 2026-10-27): OpenCV 5 removed CascadeClassifier
    and the haarcascade XML files. This fallback therefore
    requires opencv-python-headless < 5 (see requirements_face.txt).
    If it is missing, a clear RuntimeError is raised instead of
    a confusing AttributeError, and the caller should use YOLO.
    """
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            "Haar fallback needs OpenCV 4 (opencv-python-headless<5). "
            "OpenCV 5 removed CascadeClassifier. Install OpenCV 4 "
            "or use YOLO detection instead."
        )
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    # Two passes: strict first; if nothing is found, a relaxed
    # pass. Tightly cropped face photos (like RAF-DB's aligned
    # 100x100 images) fail the strict pass - verified live
    # 2026-11-22 - but are found by the relaxed one.
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
    boxes = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    return boxes, "haar"


def detect_with_yolo(image_bgr, model_path="yolov8n-face.pt"):
    """YOLOv8n-face. Returns (boxes, 'yolo'). Raises if unavailable.

    Runs in a subprocess (yolo_worker.py) on purpose:
    TensorFlow and PyTorch both bundle LLVM and crash one
    process when loaded together (verified live 2026-11-22),
    so PyTorch never enters the caller's process. The image
    is sent to the worker in memory (stdin), never saved.
    """
    import json
    import os
    import subprocess
    import sys

    # If the weights are not where the caller pointed, also
    # look next to this file - the package ships the weights
    # in face_emotion/ so the default works out of the box.
    if not os.path.exists(model_path):
        package_candidate = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), os.path.basename(model_path)
        )
        if os.path.exists(package_candidate):
            model_path = package_candidate

    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Could not encode image for the YOLO worker")
    worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo_worker.py")
    proc = subprocess.run(
        [sys.executable, worker, model_path],
        input=encoded.tobytes(),
        capture_output=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "YOLO worker error: " + proc.stderr.decode(errors="replace")[-300:]
        )
    data = json.loads(proc.stdout.decode().strip().splitlines()[-1])
    if "error" in data:
        raise RuntimeError(f"YOLO worker: {data['error']}")
    return [tuple(b) for b in data["boxes"]], "yolo"


def detect_faces(image_bgr, prefer="yolo"):
    """Detect faces. prefer='yolo' tries YOLO first, then Haar.

    If YOLO runs but finds no face, Haar still gets a try -
    the two detectors miss different faces.
    """
    if prefer == "yolo":
        try:
            boxes, detector = detect_with_yolo(image_bgr)
            if boxes:
                return boxes, detector
            print("YOLO found no face, trying Haar.")
        except Exception as exc:
            print(f"YOLO detection unavailable ({exc}), falling back to Haar.")
        return detect_with_haar(image_bgr)
    return detect_with_haar(image_bgr)


def crop_and_prepare(image_bgr, box):
    """Crop one face box, grayscale, resize to 48x48, scale to 0-1.

    Returns a numpy array of shape (1, 48, 48, 1), ready for
    the FER2013 CNN. This format must match train_face.py.
    """
    x, y, w, h = box
    height, width = image_bgr.shape[:2]
    x = max(0, x)
    y = max(0, y)
    w = min(w, width - x)
    h = min(h, height - y)
    if w <= 0 or h <= 0:
        raise ValueError("Face box is outside the image.")
    face = image_bgr[y:y + h, x:x + w]
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48))
    array = resized.astype("float32") / 255.0
    return np.expand_dims(np.expand_dims(array, axis=-1), axis=0)
