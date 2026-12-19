"""
REST API for Facial Emotion Recognition
Upload a face image → get back the predicted emotion

Run with: uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
Test at:  http://localhost:8000/docs
"""

import io
import time
import numpy as np
from PIL import Image
from datetime import datetime
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
import cv2

# ============================================
# SETUP
# ============================================
app = FastAPI(
    title="Facial Emotion Recognition API",
    description="Upload a face image to detect the emotion. Built with a CNN trained on FER-2013 images with FER+ labels.",
    version="1.0.0"
)

MODEL_PATH = "models/emotion_model.keras"  # FER+ CNN, inference-only copy (in the repo)
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Load model when API starts
print("Loading emotion recognition model...")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Store prediction logs for the dashboard
prediction_logs = []


# ============================================
# ROUTES (API ENDPOINTS)
# ============================================

@app.get("/")
def home():
    """
    Home page - shows API status.
    Visit http://localhost:8000/ to see this.
    """
    return {
        "status": "running",
        "message": "Facial Emotion Recognition API",
        "model": "CNN, FER+ labels (76.63% accuracy)",
        "emotions": EMOTIONS,
        "how_to_use": "Send a POST request to /predict with a face image",
        "docs": "Visit /docs for interactive testing",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/health")
def health_check():
    """
    Health check - tells you if everything is working.
    Visit http://localhost:8000/health
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "total_predictions": len(prediction_logs),
        "uptime": "active"
    }


@app.post("/predict")
async def predict_emotion(file: UploadFile = File(...)):
    """
    THE MAIN ENDPOINT - Upload a face image, get emotion back.

    How to test:
    1. Go to http://localhost:8000/docs
    2. Click on /predict
    3. Click "Try it out"
    4. Upload a face image
    5. Click "Execute"

    Returns:
    - emotion: The predicted emotion (e.g., "happy")
    - confidence: How sure the model is (0-100%)
    - all_scores: Confidence for each of the 7 emotions
    - latency_ms: How long the prediction took
    """
    start_time = time.time()

    try:
        # Read the uploaded image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("L")  # Convert to grayscale
        image_array = np.array(image)

        # Detect face in the image
        faces = face_cascade.detectMultiScale(
            image_array,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "No face detected in the image.",
                    "tip": "Please upload a clear photo with a visible face. Good lighting helps!"
                }
            )

        # Use the largest face found
        faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        x, y, w, h = faces_sorted[0]
        face = image_array[y:y+h, x:x+w]

        # Preprocess for our model
        face_resized = cv2.resize(face, (48, 48))
        face_normalized = face_resized / 255.0
        face_input = face_normalized.reshape(1, 48, 48, 1)

        # Predict!
        prediction = model.predict(face_input, verbose=0)
        emotion_index = int(np.argmax(prediction[0]))
        confidence = float(prediction[0][emotion_index]) * 100
        latency = (time.time() - start_time) * 1000  # milliseconds

        # Build response
        result = {
            "emotion": EMOTIONS[emotion_index],
            "confidence": round(confidence, 2),
            "all_scores": {
                EMOTIONS[i]: round(float(prediction[0][i]) * 100, 2)
                for i in range(len(EMOTIONS))
            },
            "faces_found": len(faces),
            "face_location": {
                "x": int(x), "y": int(y),
                "width": int(w), "height": int(h)
            },
            "latency_ms": round(latency, 2),
            "timestamp": datetime.now().isoformat()
        }

        # Save to logs (for dashboard)
        prediction_logs.append(result)

        return result

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Prediction failed: {str(e)}"}
        )


@app.get("/stats")
def get_stats():
    """
    Get prediction statistics - used by the dashboard.
    Visit http://localhost:8000/stats
    """
    if not prediction_logs:
        return {
            "message": "No predictions yet. Upload an image to /predict first!",
            "total_predictions": 0
        }

    latencies = [log["latency_ms"] for log in prediction_logs]
    emotions = [log["emotion"] for log in prediction_logs]
    confidences = [log["confidence"] for log in prediction_logs]

    return {
        "total_predictions": len(prediction_logs),
        "average_confidence": round(np.mean(confidences), 2),
        "latency": {
            "average_ms": round(np.mean(latencies), 2),
            "min_ms": round(min(latencies), 2),
            "max_ms": round(max(latencies), 2)
        },
        "emotion_distribution": {
            e: emotions.count(e) for e in EMOTIONS
        },
        "recent_predictions": prediction_logs[-10:]
    }


@app.get("/emotions")
def list_emotions():
    """
    List all emotions the model can detect.
    Visit http://localhost:8000/emotions
    """
    return {
        "emotions": EMOTIONS,
        "count": len(EMOTIONS),
        "model": "CNN trained on FER+ labels",
        "accuracy": "76.63%"
    }