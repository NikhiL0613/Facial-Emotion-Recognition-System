"""
Real-Time Facial Emotion Detection using Webcam
Opens your camera and shows detected emotions on your face LIVE!

Press 'Q' to quit the camera window.
"""

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ============================================
# CONFIGURATION
# ============================================
MODEL_PATH = "models/saved/ferplus_cnn_model.keras"  # FER+ CNN, inference-only copy (in the repo)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Colors for each emotion (BGR format for OpenCV)
EMOTION_COLORS = {
    "Angry":    (0, 0, 255),      # Red
    "Disgust":  (0, 128, 0),      # Green
    "Fear":     (128, 0, 128),    # Purple
    "Happy":    (0, 255, 255),    # Yellow
    "Neutral":  (200, 200, 200),  # Gray
    "Sad":      (255, 0, 0),      # Blue
    "Surprise": (0, 165, 255)     # Orange
}

# ============================================
# LOAD MODEL
# ============================================
print("=" * 50)
print("  FACIAL EMOTION RECOGNITION - LIVE CAMERA")
print("=" * 50)
print("\nLoading emotion model...")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

# Load OpenCV's built-in face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ============================================
# START WEBCAM
# ============================================
print("\nStarting webcam...")
print("Press 'Q' to quit.\n")

cap = cv2.VideoCapture(0)  # 0 = your default camera

# Check if camera opened
if not cap.isOpened():
    print("ERROR: Could not open webcam!")
    print("Make sure:")
    print("  1. Your camera is connected")
    print("  2. No other app is using it (close Zoom, Teams, etc.)")
    print("  3. Camera permissions are allowed")
    exit()

# Make the window resizable
cv2.namedWindow("Emotion Recognition", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Emotion Recognition", 800, 600)

while True:
    # Read a frame from camera
    ret, frame = cap.read()
    if not ret:
        print("Failed to read from camera")
        break

    # Flip the frame (mirror effect - more natural)
    frame = cv2.flip(frame, 1)

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48)
    )

    for (x, y, w, h) in faces:
        # Extract face region
        face_roi = gray[y:y+h, x:x+w]

        # Resize to 48x48 (what our model expects)
        face_resized = cv2.resize(face_roi, (48, 48))

        # Normalize pixels: 0-255 -> 0-1
        face_normalized = face_resized / 255.0

        # Reshape for model: (1, 48, 48, 1)
        face_input = face_normalized.reshape(1, 48, 48, 1)

        # Predict emotion!
        prediction = model.predict(face_input, verbose=0)
        emotion_index = np.argmax(prediction[0])
        emotion_label = EMOTIONS[emotion_index]
        confidence = prediction[0][emotion_index] * 100

        # Get color for this emotion
        color = EMOTION_COLORS[emotion_label]

        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Draw emotion label background
        label = f"{emotion_label}: {confidence:.1f}%"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.rectangle(
            frame,
            (x, y - label_size[1] - 15),
            (x + label_size[0] + 10, y),
            color, -1  # Filled rectangle
        )

        # Draw emotion text (white on colored background)
        cv2.putText(
            frame, label,
            (x + 5, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (255, 255, 255), 2
        )

        # Draw confidence bar below face
        bar_x = x
        bar_y = y + h + 8
        bar_width = w
        bar_height = 12
        filled_width = int(bar_width * (confidence / 100))

        # Background bar (dark)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            (50, 50, 50), -1
        )
        # Filled bar (colored)
        cv2.rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + filled_width, bar_y + bar_height),
            color, -1
        )

        # Show all emotion scores on the side
        score_x = x + w + 15
        for i, (emotion, score) in enumerate(zip(EMOTIONS, prediction[0])):
            score_pct = score * 100
            score_color = EMOTION_COLORS[emotion]
            y_pos = y + 20 + (i * 25)

            # Only draw if within frame bounds
            if score_x + 150 < frame.shape[1] and y_pos < frame.shape[0]:
                cv2.putText(
                    frame,
                    f"{emotion}: {score_pct:.0f}%",
                    (score_x, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, score_color, 1
                )

    # Instructions at the top
    cv2.putText(
        frame,
        "Press 'Q' to quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    # Show face count
    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 255, 0), 2
    )

    # Display the frame
    cv2.imshow("Emotion Recognition", frame)

    # Press 'Q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("\nCamera closed. Goodbye!")