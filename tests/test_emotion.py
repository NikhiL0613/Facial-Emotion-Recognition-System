"""
Run from the repo root:  python tests/test_emotion.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.emotion import EMOTIONS, MODEL_PATH, detect_faces, load_model, predict_face
import ferplus_upgrade


def test_labels_match_training_folders():
    # Keras numbers classes by sorted folder name. A mismatch here mislabels
    # every prediction without raising any error.
    assert EMOTIONS == sorted(ferplus_upgrade.EMOTION_FOLDERS), EMOTIONS


def test_blank_image_has_no_face():
    assert detect_faces(np.zeros((200, 200), dtype=np.uint8)) == []


def test_model_returns_seven_probabilities():
    if not MODEL_PATH.exists():
        print("  (skipped: no trained model yet)")
        return
    scores = predict_face(load_model(), np.full((100, 100), 128, np.uint8), (10, 10, 80, 80))
    assert list(scores) == EMOTIONS
    assert abs(sum(scores.values()) - 1) < 1e-3, scores


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
