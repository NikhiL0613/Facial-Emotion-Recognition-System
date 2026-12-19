"""
Facial Emotion Recognition — standalone Streamlit app.
Take a photo or upload one; every face found gets scored for 7 emotions.

Run with: streamlit run src/dashboard/app.py
Opens at:  http://localhost:8501
"""

import hashlib
import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for `src.`
from src.emotion import EMOTIONS, MODEL_PATH, detect_faces, load_metrics, load_model, predict_face

MAX_SIDE = 1024  # phone photos are huge; face detection doesn't need more

COLORS = {  # muted, readable on white
    "angry": "#9F2F2D", "disgust": "#346538", "fear": "#6B4E9B", "happy": "#956400",
    "neutral": "#787774", "sad": "#1F6C9F", "surprise": "#B35A1F",
}

st.set_page_config(page_title="Facial Emotion Recognition", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500&display=swap');
h1, h2, h3, h4 { font-family: 'Newsreader', Georgia, serif !important; letter-spacing: -0.02em; font-weight: 500 !important; }
h1 { font-size: 2.6rem !important; line-height: 1.1 !important; }
.meta { font-family: 'SF Mono', 'JetBrains Mono', Consolas, monospace; font-size: 0.8rem; color: #787774; }
.lead { color: #787774; font-size: 1.05rem; margin-top: -0.4rem; }
.big { font-family: 'Newsreader', Georgia, serif; font-size: 2.2rem; line-height: 1.1; }
.row { display: grid; grid-template-columns: 80px 1fr 52px; gap: 10px; align-items: center; margin: 6px 0; font-size: 0.9rem; }
.track { background: #F1F0ED; border-radius: 3px; height: 8px; overflow: hidden; }
.fill { height: 8px; border-radius: 3px; }
.num { text-align: right; font-family: Consolas, monospace; color: #787774; font-size: 0.8rem; }
.tag { display: inline-block; padding: 2px 10px; border-radius: 9999px; font-size: 0.7rem;
       letter-spacing: 0.05em; text-transform: uppercase; background: #F1F0ED; color: #2F3437; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data(max_entries=50)
def analyze(image_bytes):
    """Faces and emotion scores for one photo. Cached so a rerun doesn't re-predict."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    rgb = np.array(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    model = get_model()  # loaded once at startup; not part of the timing
    start = time.perf_counter()
    faces = [(box, predict_face(model, gray, box)) for box in detect_faces(gray)]
    latency_ms = (time.perf_counter() - start) * 1000
    return rgb, faces, latency_ms


def annotate(rgb, faces):
    out = rgb.copy()
    t = max(2, out.shape[1] // 300)
    for (x, y, w, h), scores in faces:
        emotion = max(scores, key=scores.get)
        color = tuple(int(COLORS[emotion][i:i + 2], 16) for i in (1, 3, 5))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, t)
        label = f"{emotion} {scores[emotion] * 100:.0f}%"
        scale = max(0.5, w / 250)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
        cv2.rectangle(out, (x, max(0, y - th - 10)), (x + tw + 8, y), color, -1)
        cv2.putText(out, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t)
    return out


def score_bars(scores):
    rows = "".join(
        f'<div class="row"><span>{e}</span>'
        f'<div class="track"><div class="fill" style="width:{p * 100:.1f}%;background:{COLORS[e]}"></div></div>'
        f'<span class="num">{p * 100:.1f}%</span></div>'
        for e, p in sorted(scores.items(), key=lambda kv: -kv[1])
    )
    st.markdown(rows, unsafe_allow_html=True)


# ============================================
# HEADER
# ============================================
metrics = load_metrics()
st.title("Facial Emotion Recognition")
st.markdown('<p class="lead">Take a photo or upload one. The model finds every face and scores seven emotions.</p>',
            unsafe_allow_html=True)
if metrics:
    st.markdown(
        f'<p class="meta">CNN &middot; FER+ labels &middot; {metrics["test_accuracy"]}% accuracy on '
        f'{metrics["test_images"]:,} held-out test images</p>', unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python scripts/ferplus_upgrade.py` first (see README).")
    st.stop()
with st.spinner("Loading the model (first visit only)..."):
    get_model()

st.divider()

# ============================================
# INPUT + RESULT
# ============================================
if "history" not in st.session_state:
    st.session_state.history, st.session_state.seen = [], set()

left, right = st.columns([1, 1], gap="large")
with left:
    cam_tab, upload_tab = st.tabs(["Camera", "Upload a photo"])
    with cam_tab:
        shot = st.camera_input("Look at the camera and make a face", label_visibility="collapsed")
    with upload_tab:
        upload = st.file_uploader("Photo with one or more faces", type=["jpg", "jpeg", "png", "webp"])
    photo = shot or upload

with right:
    if not photo:
        st.markdown("#### Waiting for a photo")
        st.caption("Tips: face the camera, good light, one face fills a good part of the frame.")
    else:
        data = photo.getvalue()
        rgb, faces, latency_ms = analyze(data)
        if not faces:
            st.warning("No face found. Try facing the camera directly, with more light.")
            st.image(rgb, width="stretch")
        else:
            box, scores = faces[0]  # largest face
            top = max(scores, key=scores.get)
            st.markdown(f'<span class="tag">{"largest face" if len(faces) > 1 else "result"}</span>'
                        f'<div class="big" style="color:{COLORS[top]}">{top.capitalize()}</div>',
                        unsafe_allow_html=True)
            score_bars(scores)
            n = len(faces)
            st.markdown(f'<p class="meta">{n} face{"s" * (n > 1)} &middot; {latency_ms:.0f} ms</p>',
                        unsafe_allow_html=True)
            st.image(annotate(rgb, faces), width="stretch")

            key = hashlib.md5(data).hexdigest()
            if key not in st.session_state.seen:
                st.session_state.seen.add(key)
                st.session_state.history += [
                    {"emotion": max(s, key=s.get), "confidence": max(s.values()) * 100, "latency_ms": latency_ms}
                    for _, s in faces
                ]

# ============================================
# THIS SESSION
# ============================================
history = st.session_state.history
if history:
    st.divider()
    st.subheader("This session")
    emotions = [h["emotion"] for h in history]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Faces analyzed", len(history))
    k2.metric("Avg confidence", f"{np.mean([h['confidence'] for h in history]):.0f}%")
    k3.metric("Avg response time", f"{np.mean([h['latency_ms'] for h in history]):.0f} ms")
    k4.metric("Most common", max(set(emotions), key=emotions.count).capitalize())
    st.bar_chart({e: emotions.count(e) for e in EMOTIONS}, color="#2F3437", height=220)
    if st.button("Clear session"):
        st.session_state.history, st.session_state.seen = [], set()
        st.rerun()

# ============================================
# HOW IT WORKS
# ============================================
st.divider()
with st.expander("How it works, and where it struggles"):
    st.markdown(
        "1. **Find faces** with OpenCV's Haar cascade detector.\n"
        "2. **Crop each face** to 48x48 grayscale, the format of the training data.\n"
        "3. **Score 7 emotions** with a 4-block CNN trained on FER+, Microsoft's crowd-sourced "
        "relabeling of the FER-2013 dataset (10 annotators per image).\n\n"
        "Scores are the model's confidence, not a fact about how someone feels. "
        "Expressions are ambiguous, and the training faces are small 48x48 web photos, "
        "mostly front-facing, so side angles and poor light lower accuracy."
    )
    if metrics.get("per_class_accuracy"):
        st.markdown("**Accuracy per emotion on the test set**")
        score_bars({e: a / 100 for e, a in metrics["per_class_accuracy"].items()})
        st.caption(metrics.get("note") or
                   f"Trained {metrics['trained_on']} for {metrics['epochs_run']} epochs.")
