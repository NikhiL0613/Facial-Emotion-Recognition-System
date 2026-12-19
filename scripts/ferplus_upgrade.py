"""
FER+ Label Upgrade & Retraining — FIXED VERSION
"""

import os
import sys
import csv
import numpy as np
from collections import Counter
from PIL import Image

# ============================================
# CONFIGURATION
# ============================================
DATA_DIR = os.path.join(os.getcwd(), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
FERPLUS_DIR = os.path.join(DATA_DIR, "ferplus")
FERPLUS_CSV_PATH = os.path.join(DATA_DIR, "fer2013new.csv")
FER_CSV_PATH = os.path.join(RAW_DIR, "fer2013.csv")

EMOTION_FOLDERS = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
# FER+ CSV columns: usage, neutral, happiness, surprise, sadness, anger, disgust, fear, contempt, unknown, NF


def step1_download_ferplus():
    """Download FER+ labels if not already present"""
    print("=" * 60)
    print("  STEP 1: Checking FER+ labels")
    print("=" * 60)

    if os.path.exists(FERPLUS_CSV_PATH):
        print(f"  Already have: {FERPLUS_CSV_PATH}")
        return True

    import urllib.request
    url = "https://raw.githubusercontent.com/microsoft/FERPlus/master/fer2013new.csv"
    try:
        print(f"  Downloading from Microsoft GitHub...")
        urllib.request.urlretrieve(url, FERPLUS_CSV_PATH)
        print(f"  Saved to: {FERPLUS_CSV_PATH}")
        return True
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def step2_create_dataset():
    """Create FER+ dataset by merging original CSV with corrected labels"""
    print("\n" + "=" * 60)
    print("  STEP 2: Creating FER+ dataset")
    print("=" * 60)

    if os.path.isdir(os.path.join(FERPLUS_DIR, "test", "happy")) and \
            os.listdir(os.path.join(FERPLUS_DIR, "test", "happy")):
        print(f"  Already built: {FERPLUS_DIR} (delete it to rebuild)")
        return True

    # Create output folders
    for split in ["train", "test"]:
        for emotion in EMOTION_FOLDERS:
            os.makedirs(os.path.join(FERPLUS_DIR, split, emotion), exist_ok=True)

    # Read both CSV files
    print("  Reading fer2013.csv...")
    with open(FER_CSV_PATH, "r") as f:
        fer_reader = csv.reader(f)
        fer_header = next(fer_reader)  # Skip header: emotion, pixels, Usage
        fer_rows = list(fer_reader)
    print(f"  FER2013 rows: {len(fer_rows)}")
    print(f"  FER2013 columns: {fer_header}")

    print("  Reading fer2013new.csv...")
    with open(FERPLUS_CSV_PATH, "r") as f:
        fp_reader = csv.reader(f)
        fp_header = next(fp_reader)  # Skip header
        fp_rows = list(fp_reader)
    print(f"  FER+ rows: {len(fp_rows)}")

    # Process each image
    stats = {"train": Counter(), "test": Counter(), "skipped": 0, "total": 0}

    num_rows = min(len(fer_rows), len(fp_rows))
    print(f"\n  Processing {num_rows} images...")

    for idx in range(num_rows):
        fer_row = fer_rows[idx]
        fp_row = fp_rows[idx]

        stats["total"] += 1

        # Parse FER2013 row: emotion, pixels, Usage
        try:
            pixels = fer_row[1]  # Column 1 = pixel string
            usage = fer_row[2].strip()  # Column 2 = Training/PublicTest/PrivateTest
        except IndexError:
            stats["skipped"] += 1
            continue

        # Parse FER+ row: usage, neutral, happiness, surprise, sadness, anger, disgust, fear, contempt, unknown, NF
        try:
            votes = [int(fp_row[i]) for i in range(2, 9)]  # Columns 2-8 (7 emotions)
        except (ValueError, IndexError):
            stats["skipped"] += 1
            continue

        # Check NF (Not a Face) votes
        try:
            nf_votes = int(fp_row[11]) if len(fp_row) > 11 else 0
            unknown_votes = int(fp_row[10]) if len(fp_row) > 10 else 0

        except ValueError:
            nf_votes = 0
            unknown_votes = 0

        # Skip if too many NF or unknown votes
        if nf_votes >= 5 or unknown_votes >= 5:
            stats["skipped"] += 1
            continue

        # Get majority vote
        max_vote = max(votes)
        if max_vote == 0:
            stats["skipped"] += 1
            continue

        emotion_idx = votes.index(max_vote)
        emotion_name = EMOTION_FOLDERS[emotion_idx]

        # Determine split
        if "Training" in usage:
            split = "train"
        else:
            split = "test"

        # Convert pixels to image
        try:
            pixel_values = [int(p) for p in pixels.split()]
            if len(pixel_values) != 2304:
                stats["skipped"] += 1
                continue

            img_array = np.array(pixel_values, dtype=np.uint8).reshape(48, 48)
            img = Image.fromarray(img_array)

            filename = f"fer{idx:08d}.png"
            save_path = os.path.join(FERPLUS_DIR, split, emotion_name, filename)
            img.save(save_path)
            stats[split][emotion_name] += 1

        except Exception:
            stats["skipped"] += 1
            continue

        # Progress
        if (idx + 1) % 5000 == 0:
            print(f"  Processed {idx + 1}/{num_rows}...")

    # Print summary
    print(f"\n  DONE! Dataset created at: {FERPLUS_DIR}")
    print(f"  Total processed: {stats['total']}")
    print(f"  Skipped (NF/invalid): {stats['skipped']}")
    print(f"\n  Training set:")
    for emotion in EMOTION_FOLDERS:
        count = stats["train"][emotion]
        bar = "#" * (count // 200)
        print(f"    {emotion:10s}: {count:5d} {bar}")
    print(f"    TOTAL: {sum(stats['train'].values())}")
    print(f"\n  Test set:")
    for emotion in EMOTION_FOLDERS:
        print(f"    {emotion:10s}: {stats['test'][emotion]:5d}")
    print(f"    TOTAL: {sum(stats['test'].values())}")

    total_images = sum(stats["train"].values()) + sum(stats["test"].values())
    return total_images > 0


def build_cnn():
    """The 4-block CNN (same architecture as the original 68% baseline)."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import (
        Conv2D, MaxPooling2D, Dense, Dropout, Flatten, BatchNormalization, Input
    )
    return Sequential([
        Input((48, 48, 1)),
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(), Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(), MaxPooling2D((2,2)), Dropout(0.25),

        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(), Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(), MaxPooling2D((2,2)), Dropout(0.25),

        Conv2D(256, (3,3), activation="relu", padding="same"),
        BatchNormalization(), Conv2D(256, (3,3), activation="relu", padding="same"),
        BatchNormalization(), MaxPooling2D((2,2)), Dropout(0.25),

        Conv2D(512, (3,3), activation="relu", padding="same"),
        BatchNormalization(), Conv2D(512, (3,3), activation="relu", padding="same"),
        BatchNormalization(), MaxPooling2D((2,2)), Dropout(0.25),

        Flatten(),
        Dense(512, activation="relu"), BatchNormalization(), Dropout(0.5),
        Dense(256, activation="relu"), BatchNormalization(), Dropout(0.5),
        Dense(7, activation="softmax")
    ])


def step3_train():
    """Train CNN with FER+ labels"""
    print("\n" + "=" * 60)
    print("  STEP 3: Training CNN with FER+ corrected labels")
    print("=" * 60)

    import tensorflow as tf
    from tensorflow.keras import layers, Sequential
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    )
    from tensorflow.keras.utils import image_dataset_from_directory
    import matplotlib.pyplot as plt

    IMG_SIZE = 48
    BATCH_SIZE = 64
    EPOCHS = int(os.environ.get("EPOCHS", 50))  # EPOCHS=1 for a quick smoke test
    MODEL_SAVE_PATH = "models/saved/ferplus_cnn_model.keras"
    os.makedirs("models/saved", exist_ok=True)
    train_dir = os.path.join(FERPLUS_DIR, "train")

    # Classes are numbered in sorted folder order (src/emotion.py relies on this)
    load = dict(image_size=(IMG_SIZE, IMG_SIZE), color_mode="grayscale",
                batch_size=BATCH_SIZE, label_mode="categorical")
    print("\n  Loading FER+ training data...")
    train_ds, val_ds = image_dataset_from_directory(
        train_dir, validation_split=0.2, subset="both", seed=42, **load)
    test_ds = image_dataset_from_directory(
        os.path.join(FERPLUS_DIR, "test"), shuffle=False, **load)

    # Same augmentation as before (rotation 15 deg, shift 15%, flip, zoom 10%,
    # brightness +-20%), applied to training batches only.
    augment = Sequential([
        layers.RandomRotation(15 / 360), layers.RandomTranslation(0.15, 0.15),
        layers.RandomFlip("horizontal"), layers.RandomZoom(0.1),
        layers.RandomBrightness(0.2, value_range=(0, 1)),
    ])
    scale = lambda x, y: (x / 255.0, y)
    AUTO = tf.data.AUTOTUNE
    train_ds = (train_ds.map(scale).cache()
                .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTO)
                .prefetch(AUTO))
    val_ds = val_ds.map(scale).cache().prefetch(AUTO)
    test_ds = test_ds.map(scale).cache().prefetch(AUTO)

    # Class weights from folder counts (rare classes like disgust count more)
    class_counts = [len(os.listdir(os.path.join(train_dir, c))) for c in sorted(EMOTION_FOLDERS)]
    total, n_classes = sum(class_counts), len(class_counts)
    class_weights = {i: total / (n_classes * cnt) for i, cnt in enumerate(class_counts)}
    test_labels = np.concatenate([np.argmax(y, axis=1) for _, y in test_ds])

    print(f"\n  Training batches: {len(train_ds)}, validation: {len(val_ds)}")
    print(f"  Test images:      {len(test_labels)}")
    print(f"  Classes:          {sorted(EMOTION_FOLDERS)}")

    model = build_cnn()
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss="categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=5, min_lr=1e-7, verbose=1),
        ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy",
                        save_best_only=True, verbose=1)
    ]

    print("\n  Training started! Same model, BETTER labels.\n")
    history = model.fit(
        train_ds, validation_data=val_ds,
        epochs=EPOCHS, callbacks=callbacks,
        class_weight=class_weights, verbose=1
    )

    # Evaluate (EarlyStopping restored the best weights)
    print("\n" + "=" * 60)
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\n  FER+ CNN Accuracy: {test_acc * 100:.2f}%")

    preds = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    per_class = {
        c: round(float(np.mean(preds[test_labels == i] == i)) * 100, 2)
        for i, c in enumerate(sorted(EMOTION_FOLDERS))
    }
    for c, acc in per_class.items():
        print(f"    {c:10s}: {acc:.2f}%")
    print("=" * 60)

    # Save a never-compiled copy: same predictions, no Adam state, 29 MB instead of 86.
    # (Keras 3 copies the optimizer on clone_model and ignores include_optimizer.)
    import json
    from datetime import date
    clean = build_cnn()
    clean.set_weights(model.get_weights())
    clean.save(MODEL_SAVE_PATH)
    with open("models/saved/ferplus_metrics.json", "w") as f:
        json.dump({
            "test_accuracy": round(float(test_acc) * 100, 2),
            "per_class_accuracy": per_class,
            "test_images": int(len(test_labels)),
            "epochs_run": len(history.history["loss"]),
            "trained_on": date.today().isoformat(),
        }, f, indent=2)

    # Save plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history["accuracy"], label="Training")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title("FER+ CNN Accuracy"); ax1.legend(); ax1.grid(True)
    ax2.plot(history.history["loss"], label="Training")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title("FER+ CNN Loss"); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.savefig("models/saved/training_history_ferplus.png", dpi=150)
    plt.close()

    return test_acc


# ============================================
# RUN
# ============================================
if __name__ == "__main__":
    print("=" * 60)
    print("  FER+ UPGRADE — Better labels, better accuracy")
    print("=" * 60)

    if not step1_download_ferplus():
        sys.exit(1)

    if not os.path.exists(FER_CSV_PATH):
        print(f"\n  ERROR: fer2013.csv not found at {FER_CSV_PATH}")
        sys.exit(1)

    if not step2_create_dataset():
        print("\n  ERROR: No images were created. Check your fer2013.csv file.")
        sys.exit(1)

    accuracy = step3_train()

    print("\n" + "=" * 60)
    print("  ALL DONE!")
    print(f"  Model: models/saved/ferplus_cnn_model.keras")
    print(f"  To use in live camera, change MODEL_PATH in")
    print(f"  src/realtime_detector.py to:")
    print(f'  MODEL_PATH = "models/saved/ferplus_cnn_model.keras"')
    print("=" * 60)