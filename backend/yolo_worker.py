"""YOLO face detection worker - runs in a SEPARATE process.

Why a separate process (verified live, 2026-11-22):
TensorFlow and PyTorch both bundle LLVM, and loading both
into one process aborts the server with
"LLVM ERROR: inconsistency in registered CommandLine options".
So the backend never imports PyTorch itself. It sends the
photo bytes to this worker on stdin, the worker runs
YOLOv8n-face (PyTorch only) and prints the face boxes as
JSON on stdout. The photo is never written to disk.

Usage:  python yolo_worker.py <weights_path>   (image on stdin)
Output: {"boxes": [[x, y, w, h], ...]}  or  {"error": "..."}
"""

import json
import sys


def main():
    weights = sys.argv[1]
    data = sys.stdin.buffer.read()
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        print(json.dumps({"error": "unreadable image"}))
        return
    from ultralytics import YOLO

    model = YOLO(weights)
    results = model(image, verbose=False)
    boxes = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes.xyxy:
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            boxes.append([x1, y1, x2 - x1, y2 - y1])
    print(json.dumps({"boxes": boxes}))


if __name__ == "__main__":
    main()
