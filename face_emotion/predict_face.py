"""Predict face emotion from one image file.

Steps, in order:
    1. Read image with OpenCV.
    2. Detect faces (YOLO first, Haar fallback — see detect.py).
    3. For each face: crop, 48x48 grayscale, CNN predict.
    4. Return the strongest face (largest box) plus all faces.

If no face is found, this returns a clear result with
emotion=None, NOT a guessed emotion. That is deliberate:
"no face" must never be reported as an emotion.
"""

import cv2

from face_emotion.detect import crop_and_prepare, detect_faces
from face_emotion.emotion_cnn import EMOTION_LABELS


def predict_face(image_path, model, prefer="yolo"):
    """Predict emotion for the largest face in image_path."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    boxes, detector = detect_faces(image, prefer=prefer)
    if not boxes:
        return {"emotion": None, "detector": detector, "faces": [], "message": "No face found."}
    faces = []
    for box in boxes:
        prepared = crop_and_prepare(image, box)
        probabilities = model.predict(prepared, verbose=0)[0]
        best = int(probabilities.argmax())
        faces.append({
            "box": [int(v) for v in box],
            "emotion": EMOTION_LABELS[best],
            "confidence": float(probabilities[best]),
            "top3": [
                {"emotion": EMOTION_LABELS[i], "probability": float(probabilities[i])}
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
        "faces": faces,
        "message": None,
    }
