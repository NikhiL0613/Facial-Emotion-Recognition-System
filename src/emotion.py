"""
Face detection + emotion prediction, shared by the API and the dashboard.
"""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "saved" / "ferplus_cnn_model.keras"
METRICS_PATH = ROOT / "models" / "saved" / "ferplus_metrics.json"

# Keras flow_from_directory numbers classes in alphabetical folder order,
# so this list must stay sorted. tests/test_emotion.py checks it.
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def load_model(path=MODEL_PATH):
    from tensorflow.keras.models import load_model as keras_load
    return keras_load(path)


def load_metrics():
    """Test-set results written by scripts/ferplus_upgrade.py, or {} if not trained yet."""
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}


def detect_faces(gray):
    """Face boxes (x, y, w, h) in a grayscale image, largest first."""
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    return sorted((tuple(int(v) for v in f) for f in faces),
                  key=lambda b: b[2] * b[3], reverse=True)


def predict_face(model, gray, box):
    """Probability (0-1) of each emotion for the face at `box`."""
    x, y, w, h = box
    face = cv2.resize(gray[y:y + h, x:x + w], (48, 48)) / 255.0
    probs = model.predict(face.reshape(1, 48, 48, 1), verbose=0)[0]
    return {e: float(p) for e, p in zip(EMOTIONS, probs)}
