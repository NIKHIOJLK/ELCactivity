"""Real-time face mask detection.

OpenCV's Haar cascade finds faces in each frame, and the MobileNetV2 classifier
trained by train.py labels every face "Mask" or "No Mask".

    python mask_detector.py                    # webcam (press q to quit)
    python mask_detector.py --image group.jpg  # one photo, writes group_result.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = (224, 224)
# OpenCV ships the standard frontal-face cascade, so no copy is needed in this repo.
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
GREEN, RED = (0, 200, 0), (0, 0, 255)


def load_model(path: str):
    if not Path(path).exists():
        sys.exit(f"Model not found: {path}\nTrain it first: python train.py --data data")
    import keras  # imported late so --help works without TensorFlow installed

    return keras.models.load_model(path)


def annotate(frame: np.ndarray, detector: cv2.CascadeClassifier, model) -> list[str]:
    """Draw a labelled box on every face in the frame; return the labels."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return []

    # The model was trained on RGB images; OpenCV frames are BGR.
    crops = [
        cv2.resize(cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2RGB), IMG_SIZE)
        for (x, y, w, h) in faces
    ]
    # One batched prediction for all faces: probability of "without_mask".
    no_mask_prob = model.predict(np.stack(crops).astype("float32"), verbose=0)[:, 0]

    labels = []
    for (x, y, w, h), p in zip(faces, no_mask_prob):
        masked = p < 0.5
        label = f"{'Mask' if masked else 'No Mask'} {max(p, 1 - p):.0%}"
        color = GREEN if masked else RED
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        labels.append(label)
    return labels


def run_image(path: str, detector: cv2.CascadeClassifier, model) -> None:
    frame = cv2.imread(path)
    if frame is None:
        sys.exit(f"Could not read image: {path}")
    labels = annotate(frame, detector, model)
    out = str(Path(path).with_name(Path(path).stem + "_result.jpg"))
    cv2.imwrite(out, frame)
    print(f"{len(labels)} face(s): {', '.join(labels) or '-'}  ->  {out}")


def run_webcam(camera: int, detector: cv2.CascadeClassifier, model) -> None:
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {camera}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotate(frame, detector, model)
            cv2.imshow("Face Mask Detector (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time face mask detection")
    parser.add_argument("--model", default="mask_detector.keras")
    parser.add_argument("--image", help="classify faces in one image instead of the webcam")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    args = parser.parse_args()

    detector = cv2.CascadeClassifier(CASCADE_PATH)
    if detector.empty():
        sys.exit(f"Could not load face detector from {CASCADE_PATH}")
    model = load_model(args.model)

    if args.image:
        run_image(args.image, detector, model)
    else:
        run_webcam(args.camera, detector, model)


if __name__ == "__main__":
    main()
