# Facial Emotion Recognition System

An AI-powered real-time facial emotion recognition system that detects and classifies 7 human emotions from facial expressions using deep learning. Built with TensorFlow/Keras, OpenCV, FastAPI, and Streamlit.

## Project Overview

This system uses Convolutional Neural Networks (CNN) trained on the FER+ dataset (Microsoft's corrected labels for FER-2013) to recognize facial emotions in real-time through a webcam feed, REST API, and an interactive analytics dashboard.

### Key Achievements
- **76.63% test accuracy** using CNN with FER+ corrected labels
- **8.49% improvement** over baseline by switching from FER-2013 to FER+ labels
- Trained and compared **4 different models** (CNN, MobileNetV2, ResNet, FER+ CNN)
- Real-time webcam detection with **color-coded emotion labels and confidence bars**
- REST API serving predictions in **about 0.3 s** per photo on a laptop CPU
- Web app: take a photo or upload one, see every face scored, with session charts

### Emotions Detected
| Emotion | Description |
|---------|-------------|
| Happy | Smiling, raised cheeks |
| Sad | Frown, drooping mouth |
| Angry | Furrowed brows, tight jaw |
| Surprise | Wide eyes, open mouth |
| Fear | Raised eyebrows, tense face |
| Disgust | Nose wrinkle, lip curl |
| Neutral | Relaxed, no expression |

## Tech Stack

| Component | Technology |
|-----------|------------|
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Haar Cascades |
| API | FastAPI, Uvicorn |
| Dashboard | Streamlit |
| Data Processing | NumPy, Pandas, Pillow |
| Visualization | Matplotlib, Seaborn |
| Language | Python 3.11 |

## Project Architecture

```
FacialEmotionRecognition/
├── data/
│   ├── raw/                    # FER-2013 original dataset
│   ├── ferplus/                # FER+ corrected dataset
│   └── processed/
├── models/
│   └── saved/                  # Trained model files (.keras)
├── src/
│   ├── emotion.py              # Face detection + prediction, shared by app and API
│   ├── data_pipeline/
│   │   └── preprocess.py       # ETL pipeline: load, normalize, augment
│   ├── training/
│   │   ├── cnn_model.py        # Custom CNN (68.14% accuracy)
│   │   ├── mobilenet_model.py  # MobileNetV2 transfer learning (39.62%)
│   │   └── improved_cnn_model.py # ResNet-style CNN (23.95%)
│   ├── api/
│   │   └── main.py             # FastAPI REST endpoints
│   ├── dashboard/
│   │   └── app.py              # Streamlit web app (camera + upload)
│   └── realtime_detector.py    # Live webcam emotion detection
├── scripts/
│   └── ferplus_upgrade.py      # FER+ label upgrade + training script
├── tests/
│   └── test_emotion.py
├── requirements.txt
└── README.md
```

## Model Comparison

| Model | Architecture | Dataset | Accuracy | Notes |
|-------|-------------|---------|----------|-------|
| Basic CNN | 4-block CNN | FER-2013 | 68.14% | Baseline model |
| MobileNetV2 | Transfer Learning | FER-2013 | 39.62% | Too complex for 48x48 images |
| Improved CNN | ResNet-style blocks | FER-2013 | 23.95% | Overly complex architecture |
| **FER+ CNN** | **4-block CNN** | **FER+** | **76.63%** | **Best model — same architecture, better labels** |

### Key Insight
> Data quality matters more than model complexity. The same CNN architecture improved by 8.49% simply by using Microsoft's FER+ corrected labels instead of the noisy FER-2013 labels. Complex architectures (ResNet, MobileNetV2) performed worse on this small 48x48 grayscale dataset.

## Features

### 1. Real-Time Webcam Detection
- Live face detection using Haar Cascades
- Color-coded emotion labels with confidence percentage
- Confidence bar visualization below each face
- All 7 emotion scores displayed side-by-side
- Mirror mode for natural interaction

### 2. REST API (FastAPI)
- `POST /predict` — Upload image, get emotion prediction
- `GET /health` — Health check endpoint
- `GET /stats` — Prediction statistics
- `GET /emotions` — List all detectable emotions
- Interactive Swagger docs at `/docs`

### 3. Web App (Streamlit)
- Take a photo with the browser camera, or upload one
- Every face is boxed and labeled; the largest gets a full 7-emotion score breakdown
- Session stats: faces analyzed, average confidence and time, emotion distribution
- "How it works" panel with per-emotion test accuracy, so the weak spots are visible
- Runs on its own (loads the model directly), so it deploys as a single app

### 4. Data Pipeline
- Automated ETL for FER-2013 and FER+ datasets
- Image normalization (0-255 to 0-1)
- Data augmentation (rotation, flip, zoom, brightness)
- Train/validation/test splitting
- Class weight balancing for imbalanced emotions

## Setup & Installation

### Prerequisites
- Python 3.10 or 3.11
- Webcam (for real-time detection)
- ~2GB disk space

### Installation

```bash
# Clone the repository
git clone https://github.com/NikhiL0613/Facial-Emotion-Recognition-System.git
cd Facial-Emotion-Recognition-System

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

The trained model (`models/saved/ferplus_cnn_model.keras`) is included, so you can go straight
to **Usage** below. The dataset is only needed to retrain.

### Retrain (optional)
1. Download FER-2013 from [Kaggle](https://www.kaggle.com/datasets/deadskull7/fer2013)
2. Place `fer2013.csv` in `data/raw/`
3. Run the FER+ script. It downloads Microsoft's FER+ labels, builds the image folders, trains,
   and writes the test results to `models/saved/ferplus_metrics.json`:
```bash
python scripts/ferplus_upgrade.py
```
Set `EPOCHS=1` for a quick smoke test.

### Tests
```bash
python tests/test_emotion.py
```

## Usage

### Web App (camera + upload)
```bash
streamlit run src/dashboard/app.py
```
Visit `http://localhost:8501`. Take a photo or upload one; every face is boxed and scored.

### Real-Time Camera Detection (desktop window)
```bash
pip uninstall -y opencv-python-headless && pip install opencv-python  # needs OpenCV's GUI build
python src/realtime_detector.py
```
Press `Q` to quit.

### Start the API
```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```
Visit `http://localhost:8000/docs` to test.

### Deploy the Web App (free)
On [Streamlit Community Cloud](https://share.streamlit.io): New app → this repo → main file
`src/dashboard/app.py` → Advanced settings → Python 3.11 → Deploy.

## Dataset

- **FER-2013**: 35,887 grayscale 48x48 face images, 7 emotion categories
- **FER+**: Same images with corrected labels by 10 crowd-sourced annotators (Microsoft)
- FER+ removes mislabeled images and "Not a Face" entries
- ~28,000 training images, ~7,000 test images after FER+ filtering

## Results

The FER+ CNN (trained March 2026, re-evaluated December 2026 with the current code):
- **76.63% test accuracy** on 7,134 held-out FER+ test images (7 classes)
- About 0.3 s per photo on a laptop CPU, face detection included

| Emotion | Test accuracy |
|---------|---------------|
| Surprise | 85.65% |
| Happy | 85.18% |
| Angry | 79.14% |
| Neutral | 71.31% |
| Sad | 67.89% |
| Fear | 61.54% |
| Disgust | 58.21% (fewest training samples) |

`models/saved/ferplus_metrics.json` holds these numbers; the app reads them from there.
The other rows in the Model Comparison table are from the original March runs and were not re-run.

## Future Improvements
- Deploy API on AWS EC2 for cloud access
- Add face alignment preprocessing using dlib
- Implement attention mechanisms for better feature extraction
- Train on larger datasets (AffectNet, RAF-DB)
- Add video emotion tracking over time
- Build mobile app with TensorFlow Lite

## License

All rights reserved. This project is shared for viewing purposes only. No permission is granted to copy, modify, distribute, or use this code without explicit written consent from the author.

## Author

**Nikhi** — Built from scratch as an end-to-end AI/ML project demonstrating deep learning, computer vision, API development, and data engineering skills.

## Citation

If referencing the FER+ dataset:
```
@inproceedings{BarsoumICMI2016,
  title={Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution},
  author={Barsoum, Emad and Zhang, Cha and Canton Ferrer, Cristian and Zhang, Zhengyou},
  booktitle={ACM International Conference on Multimodal Interaction (ICMI)},
  year={2016}
}
```
