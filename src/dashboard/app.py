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
REPO_URL = "https://github.com/NikhiL0613/Facial-Emotion-Recognition-System"

COLORS = {  # muted, readable on white
    "angry": "#9F2F2D", "disgust": "#346538", "fear": "#6B4E9B", "happy": "#956400",
    "neutral": "#787774", "sad": "#1F6C9F", "surprise": "#B35A1F",
}

st.set_page_config(page_title="Facial Emotion Recognition", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500&family=Geist+Mono:wght@400;500&display=swap');
:root { --ink:#2F3437; --muted:#787774; --line:#EAEAEA; --paper:#FFFFFF; --wash:#F3F2EF;
        --serif:'Newsreader', Georgia, serif; --mono:'Geist Mono', ui-monospace, Consolas, monospace; }
.block-container { max-width: 1120px; padding-top: 3.5rem; padding-bottom: 4rem; }
[data-testid="stHeaderActionElements"] { display: none; }
h1, h2, h3, h4 { font-family: var(--serif) !important; font-weight: 500 !important;
                 letter-spacing: -0.02em; color: var(--ink); padding: 0 !important; }

/* hero */
.hero { margin-bottom: 2.2rem; }
.eyebrow { font-family: var(--mono); font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
.hero h1 { font-size: clamp(2.4rem, 5vw, 3.5rem) !important; line-height: 1.05; margin: .7rem 0 .9rem; }
.lead { font-size: 1.1rem; color: var(--muted); max-width: 34rem; line-height: 1.6; margin: 0; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.4rem; }
.chip { display: inline-flex; align-items: center; gap: 7px; padding: 4px 12px; border: 1px solid var(--line);
        border-radius: 9999px; background: var(--paper); font-size: .8rem; color: var(--ink); }
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }

/* cards */
.st-key-input_card, .st-key-result_card { background: var(--paper); border-radius: 12px; padding: 22px; }
[data-testid="stFileUploaderDropzone"] { background: var(--wash); border: 1px dashed #D6D4CF; border-radius: 10px; }
.st-key-result_card [data-testid="stImage"] img { border-radius: 8px; max-height: 460px; object-fit: contain; }

/* result */
.verdict { border-radius: 10px; padding: 20px 22px; margin-bottom: 6px; animation: fadeUp .6s cubic-bezier(.16,1,.3,1) both; }
.verdict .tag { font-family: var(--mono); font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }
.verdict .big { font-family: var(--serif); font-size: 3rem; line-height: 1; letter-spacing: -.02em; margin-top: 8px; }
.verdict .conf { font-family: var(--mono); font-size: .85rem; color: var(--ink); margin-top: 10px; }
.row { display: grid; grid-template-columns: 76px 1fr 56px; gap: 12px; align-items: center; margin: 10px 0; font-size: .9rem; color: var(--ink); }
.track { background: var(--wash); border-radius: 4px; height: 6px; overflow: hidden; }
.fill { height: 100%; border-radius: 4px; transform-origin: left; animation: grow .7s cubic-bezier(.16,1,.3,1) both; }
.num { text-align: right; font-family: var(--mono); font-size: .78rem; color: var(--muted); }
.meta { font-family: var(--mono); font-size: .78rem; color: var(--muted); margin: 14px 0 10px; }
.empty { text-align: center; padding: 64px 20px; color: var(--muted); }
.empty h3 { font-size: 1.5rem !important; margin: 14px 0 6px; }
.empty p { max-width: 22rem; margin: 0 auto; line-height: 1.6; font-size: .95rem; }

/* sections */
.sec { font-size: 1.8rem !important; margin: 3.5rem 0 1rem; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }
.tile, .step { background: var(--paper); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; }
.tile .k { font-size: .72rem; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }
.tile .v { font-family: var(--serif); font-size: 1.9rem; line-height: 1.1; margin-top: 6px; color: var(--ink); }
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 14px; }
.step .n { font-family: var(--mono); font-size: .75rem; color: var(--muted); }
.step h4 { font-size: 1.25rem !important; margin: 8px 0 6px; }
.step p { font-size: .9rem; color: var(--muted); line-height: 1.6; margin: 0; }
.foot { margin-top: 3.5rem; padding-top: 1.2rem; border-top: 1px solid var(--line); font-size: .85rem; color: var(--muted); }
.foot a { color: var(--ink); }
@media (max-width: 760px) { .tiles { grid-template-columns: repeat(2, 1fr); } .steps { grid-template-columns: 1fr; } }

@keyframes grow { from { transform: scaleX(0); } }
@keyframes fadeUp { from { opacity: 0; transform: translateY(8px); } }
@media (prefers-reduced-motion: reduce) { .fill, .verdict { animation: none; } }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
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
    for i, ((x, y, w, h), scores) in enumerate(faces, 1):
        emotion = max(scores, key=scores.get)
        color = tuple(int(COLORS[emotion][j:j + 2], 16) for j in (1, 3, 5))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, t)
        label = f"{f'{i}. ' if len(faces) > 1 else ''}{emotion} {scores[emotion] * 100:.0f}%"
        scale = max(0.5, w / 250)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
        cv2.rectangle(out, (x, max(0, y - th - 10)), (x + tw + 8, y), color, -1)
        cv2.putText(out, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t)
    return out


def bars(rows):
    """rows: (emotion, fraction 0-1, right-hand label) -> one colored bar each, as HTML."""
    return "".join(
        f'<div class="row"><span>{e}</span><div class="track"><div class="fill" '
        f'style="width:{f * 100:.1f}%;background:{COLORS[e]}"></div></div><span class="num">{label}</span></div>'
        for e, f, label in rows)


def chip(emotion, text):
    return f'<span class="chip"><span class="dot" style="background:{COLORS[emotion]}"></span>{text}</span>'


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


# ============================================
# HEADER
# ============================================
html('<div class="hero"><div class="eyebrow">Computer vision &middot; CNN</div>'
     '<h1>Facial Emotion Recognition</h1>'
     '<p class="lead">Take a photo or upload one. The model finds every face and scores seven emotions.</p>'
     f'<div class="chips">{"".join(chip(e, e) for e in EMOTIONS)}</div></div>')

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python scripts/ferplus_upgrade.py` first (see README).")
    st.stop()
with st.spinner("Loading the model (first visit only)..."):
    get_model()

# ============================================
# INPUT + RESULT
# ============================================
if "history" not in st.session_state:
    st.session_state.history, st.session_state.seen = [], set()

left, right = st.columns([5, 6], gap="large")
with left, st.container(border=True, key="input_card"):
    cam_tab, upload_tab = st.tabs(["Camera", "Upload a photo"])
    with cam_tab:
        shot = st.camera_input("Look at the camera and make a face", label_visibility="collapsed")
    with upload_tab:
        upload = st.file_uploader("Photo with one or more faces", type=["jpg", "jpeg", "png", "webp"])
    photo = shot or upload

with right, st.container(border=True, key="result_card"):
    if not photo:
        html('<div class="empty"><svg width="56" height="56" viewBox="0 0 56 56" fill="none" stroke="#B4B2AD" '
             'stroke-width="2" aria-hidden="true"><circle cx="28" cy="28" r="24"/><circle cx="20" cy="23" r="1.5" '
             'fill="#B4B2AD"/><circle cx="36" cy="23" r="1.5" fill="#B4B2AD"/><path d="M19 35c5 5 13 5 18 0" '
             'stroke-linecap="round"/></svg><h3>No photo yet</h3>'
             '<p>Use the camera or upload a photo. Face the camera in good light for the best read.</p></div>')
    else:
        data = photo.getvalue()
        rgb, faces, latency_ms = analyze(data)
        if not faces:
            st.warning("No face found. Try facing the camera directly, with more light.")
            st.image(rgb, width="stretch")
        else:
            n = len(faces)
            scores = faces[0][1]  # largest face
            top = max(scores, key=scores.get)
            others = "".join(chip(max(s, key=s.get), f"Face {i} &middot; {max(s, key=s.get).capitalize()} "
                                  f"{max(s.values()) * 100:.0f}%") for i, (_, s) in enumerate(faces, 1))
            html(f'<div class="verdict" style="background:{COLORS[top]}12">'
                 f'<div class="tag">{f"Face 1 of {n} (largest)" if n > 1 else "Result"}</div>'
                 f'<div class="big" style="color:{COLORS[top]}">{top.capitalize()}</div>'
                 f'<div class="conf">{scores[top] * 100:.0f}% confidence</div></div>'
                 + (f'<div class="chips" style="margin:12px 0 4px">{others}</div>' if n > 1 else "")
                 + bars((e, p, f"{p * 100:.1f}%") for e, p in sorted(scores.items(), key=lambda kv: -kv[1]))
                 + f'<div class="meta">{n} face{"s" * (n > 1)} found &middot; {latency_ms:.0f} ms</div>')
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
    emotions = [h["emotion"] for h in history]
    counts = sorted(((e, emotions.count(e)) for e in EMOTIONS), key=lambda kv: -kv[1])
    tiles = [("Faces analyzed", len(history)),
             ("Avg confidence", f"{np.mean([h['confidence'] for h in history]):.0f}%"),
             ("Avg response", f"{np.mean([h['latency_ms'] for h in history]):.0f} ms"),
             ("Most common", counts[0][0].capitalize())]
    html('<h2 class="sec">This session</h2><div class="tiles">'
         + "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div></div>' for k, v in tiles)
         + '</div>' + bars((e, c / len(history), str(c)) for e, c in counts))
    if st.button("Clear session"):
        st.session_state.history, st.session_state.seen = [], set()
        st.rerun()

# ============================================
# HOW IT WORKS
# ============================================
steps = [("Find faces", "OpenCV's Haar cascade locates every face in the photo."),
         ("Crop to 48x48", "Each face becomes a small grayscale image, the format the model was trained on."),
         ("Score 7 emotions", "A 4-block CNN trained on FER+ (FER-2013 relabeled by 10 annotators per image) "
                              "gives a probability for each emotion.")]
html('<h2 class="sec">How it works</h2><div class="steps">'
     + "".join(f'<div class="step"><div class="n">0{i}</div><h4>{t}</h4><p>{d}</p></div>'
               for i, (t, d) in enumerate(steps, 1)) + '</div>')

metrics = load_metrics()
with st.expander("Accuracy per emotion, and where it struggles"):
    st.markdown("Scores are the model's confidence, not a fact about how someone feels. "
                "Expressions are ambiguous, and the training faces are small, mostly front-facing web photos, "
                "so side angles and poor light lower accuracy.")
    if metrics.get("per_class_accuracy"):
        acc = sorted(metrics["per_class_accuracy"].items(), key=lambda kv: -kv[1])
        html(bars((e, a / 100, f"{a:.1f}%") for e, a in acc))
        st.caption(metrics.get("note") or f"Trained {metrics['trained_on']} for {metrics['epochs_run']} epochs.")

html(f'<div class="foot">Built with TensorFlow, OpenCV and Streamlit &middot; '
     f'<a href="{REPO_URL}" target="_blank">Source on GitHub</a></div>')
