"""
Analytics Dashboard for Facial Emotion Recognition
Visualizes predictions, latency, and model performance

Run with: streamlit run src/dashboard/app.py
Opens at:  http://localhost:8501
"""

import streamlit as st
import requests
import numpy as np
from datetime import datetime

# ============================================
# PAGE CONFIG
# ============================================
st.set_page_config(
    page_title="Emotion Recognition Dashboard",
    page_icon="😊",
    layout="wide"
)

API_URL = "http://localhost:8000"

# ============================================
# HEADER
# ============================================
st.title("😊 Facial Emotion Recognition Dashboard")
st.markdown("Real-time monitoring and testing of emotion predictions")
st.divider()

# ============================================
# SIDEBAR - Upload & Test
# ============================================
st.sidebar.header("🔍 Test the Model")
uploaded_file = st.sidebar.file_uploader(
    "Choose a face image",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded_file:
    st.sidebar.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    if st.sidebar.button("🎯 Predict Emotion", use_container_width=True):
        try:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "image/jpeg")}
            response = requests.post(f"{API_URL}/predict", files=files)
            result = response.json()
            if "error" not in result:
                emotion = result["emotion"].upper()
                confidence = result["confidence"]
                st.sidebar.success(f"**{emotion}** — {confidence:.1f}% confident")
                st.sidebar.markdown(f"Latency: {result['latency_ms']:.0f}ms")
                if "predictions" not in st.session_state:
                    st.session_state.predictions = []
                st.session_state.predictions.append(result)
            else:
                st.sidebar.error(f"Error: {result['error']}")
        except requests.exceptions.ConnectionError:
            st.sidebar.error("API not running! Start it first.")

st.sidebar.divider()
st.sidebar.markdown("**Model Info**")
st.sidebar.markdown("- CNN (4 conv blocks)")
st.sidebar.markdown("- FER+ corrected labels")
st.sidebar.markdown("- Accuracy: 76.63%")

# ============================================
# MAIN DASHBOARD
# ============================================
if "predictions" not in st.session_state:
    st.session_state.predictions = []

# API status
api_connected = False
try:
    requests.get(f"{API_URL}/health", timeout=2)
    api_connected = True
except:
    pass

c1, c2, c3 = st.columns(3)
with c1:
    if api_connected:
        st.success("API Connected")
    else:
        st.error("API Offline")
with c2:
    st.info(f"Predictions: {len(st.session_state.predictions)}")
with c3:
    st.info(f"Time: {datetime.now().strftime('%H:%M:%S')}")

st.divider()

# ============================================
# MODEL COMPARISON
# ============================================
st.subheader("Model Comparison")
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("Basic CNN", "68.14%")
with m2:
    st.metric("MobileNetV2", "39.62%", "-28.52%", delta_color="inverse")
with m3:
    st.metric("Improved CNN", "23.95%", "-44.19%", delta_color="inverse")
with m4:
    st.metric("FER+ CNN", "76.63%", "+8.49%")

st.divider()

# ============================================
# PREDICTION RESULTS
# ============================================
if st.session_state.predictions:
    st.subheader("Prediction Results")
    predictions = st.session_state.predictions
    latencies = [p["latency_ms"] for p in predictions]
    confidences = [p["confidence"] for p in predictions]
    emotions = [p["emotion"] for p in predictions]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Total", len(predictions))
    with k2:
        st.metric("Avg Confidence", f"{np.mean(confidences):.1f}%")
    with k3:
        st.metric("Avg Latency", f"{np.mean(latencies):.0f}ms")
    with k4:
        most_common = max(set(emotions), key=emotions.count)
        st.metric("Most Common", most_common.capitalize())

    st.divider()

    ch1, ch2 = st.columns(2)
    with ch1:
        st.subheader("Emotion Distribution")
        emotion_labels = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
        emotion_counts = {e: emotions.count(e) for e in emotion_labels}
        st.bar_chart(emotion_counts)
    with ch2:
        st.subheader("Confidence Over Time")
        st.line_chart(confidences)

    st.subheader("Latency Over Time (ms)")
    st.area_chart(latencies)

    st.divider()
    st.subheader("Recent Predictions")
    for pred in reversed(predictions[-10:]):
        a, b, c, d = st.columns([2, 2, 1, 1])
        with a:
            st.write(f"**{pred['emotion'].upper()}**")
        with b:
            st.progress(pred["confidence"] / 100)
        with c:
            st.write(f"{pred['confidence']:.1f}%")
        with d:
            st.write(f"{pred['latency_ms']:.0f}ms")

    if st.button("Clear All Predictions"):
        st.session_state.predictions = []
        st.rerun()
else:
    st.info("Upload a face image in the sidebar to start seeing predictions here!")
    st.subheader("Emotions We Detect")
    emotions_info = {
        "Angry": "Furrowed brows, tight jaw",
        "Disgust": "Nose wrinkle, lip curl",
        "Fear": "Wide eyes, raised brows",
        "Happy": "Smile, raised cheeks",
        "Neutral": "Relaxed, no expression",
        "Sad": "Drooping mouth, frown",
        "Surprise": "Wide open eyes and mouth"
    }
    cols = st.columns(4)
    for i, (emotion, desc) in enumerate(emotions_info.items()):
        with cols[i % 4]:
            st.markdown(f"**{emotion}**")
            st.caption(desc)

st.divider()
st.caption("Built with Streamlit | CNN + FER+ Labels | Accuracy: 76.63%")