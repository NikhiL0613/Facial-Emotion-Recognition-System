"""
MobileNetV2 Transfer Learning for Facial Emotion Recognition
Uses a pre-trained model (trained on millions of images) and
teaches it to recognize facial emotions.

Think of it like hiring an expert photographer and teaching
them specifically about facial emotions - much faster and
more accurate than training someone from scratch!
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D,
    BatchNormalization
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ============================================
# CONFIGURATION
# ============================================
NUM_CLASSES = 7          # 7 emotions
IMG_SIZE = 48            # 48x48 pixels (same as FER-2013)
EPOCHS = 30              # Max training rounds
LEARNING_RATE = 0.0001   # How fast the model learns
BATCH_SIZE = 64          # Images processed at once
DATA_DIR = "data/raw"    # Where your dataset is
MODEL_SAVE_PATH = "models/saved/mobilenetv2_emotion_model.keras"


def load_data_rgb():
    """
    MobileNetV2 expects RGB images (3 color channels),
    but FER-2013 is grayscale (1 channel).
    Setting color_mode="rgb" converts grayscale to RGB automatically.
    """
    print("Setting up data generators...")

    # Training data with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,           # Normalize pixels: 0-255 -> 0-1
        rotation_range=15,              # Randomly rotate
        width_shift_range=0.15,         # Randomly shift left/right
        height_shift_range=0.15,        # Randomly shift up/down
        horizontal_flip=True,           # Randomly flip
        zoom_range=0.1,                 # Randomly zoom
        brightness_range=[0.8, 1.2],    # Randomly change brightness
        validation_split=0.2            # 20% for validation
    )

    # Test data - only normalize, NO augmentation
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    print("Loading training images (as RGB)...")
    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",              # 3 channels for MobileNetV2
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42
    )

    print("Loading validation images...")
    val_gen = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42
    )

    print("Loading test images...")
    test_gen = test_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "test"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    print(f"\nTraining samples:   {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples:       {test_gen.samples}")

    return train_gen, val_gen, test_gen


def build_mobilenet_model():
    """
    Transfer Learning with MobileNetV2:

    1. Load MobileNetV2 (pre-trained on ImageNet - 14 million images)
    2. Remove its original classifier (it was classifying 1000 objects)
    3. Add our own classifier (7 emotions)
    4. First train only OUR part (Phase 1)
    5. Then fine-tune the whole thing (Phase 2)
    """

    print("\nLoading MobileNetV2 (pre-trained on ImageNet)...")
    base_model = MobileNetV2(
        weights="imagenet",              # Use pre-trained weights
        include_top=False,               # Remove original classifier
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # Freeze base model - don't change its knowledge yet
    base_model.trainable = False

    # Add our emotion classification layers on top
    inputs = base_model.input
    x = base_model.output
    x = GlobalAveragePooling2D()(x)      # Compress features
    x = Dense(512, activation="relu")(x)  # Learn emotion patterns
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)                   # Prevent overfitting
    x = Dense(256, activation="relu")(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(NUM_CLASSES, activation="softmax")(x)  # 7 emotion outputs

    model = Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    total_params = model.count_params()
    trainable_params = sum(
        np.prod(v.shape) for v in model.trainable_weights
    )
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters:    {total_params - trainable_params:,}")

    return model, base_model


def train_model():
    """Train MobileNetV2 in 2 phases"""

    # Load data
    train_gen, val_gen, test_gen = load_data_rgb()

    # Build model
    model, base_model = build_mobilenet_model()

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        )
    ]

    # =============================================
    # PHASE 1: Train only our new layers (fast)
    # The base MobileNetV2 stays frozen
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 1: Training classification head only")
    print("(MobileNetV2 base is frozen - only our layers learn)")
    print("=" * 60)

    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=15,
        callbacks=callbacks,
        verbose=1
    )

    # =============================================
    # PHASE 2: Unfreeze and fine-tune everything
    # Now we let the entire model learn together
    # =============================================
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning entire model")
    print("(All layers are now learning together)")
    print("=" * 60)

    base_model.trainable = True

    # Recompile with a LOWER learning rate
    # (so we don't destroy the pre-trained knowledge)
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # =============================================
    # EVALUATE ON TEST DATA
    # =============================================
    print("\n" + "=" * 60)
    print("EVALUATING ON TEST DATA")
    print("=" * 60)

    test_loss, test_accuracy = model.evaluate(test_gen)
    print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss:     {test_loss:.4f}")

    # Save training plot
    plot_training_history(history1, history2)

    return model


def plot_training_history(history1, history2):
    """Save a plot showing both training phases"""

    # Combine histories
    acc = history1.history["accuracy"] + history2.history["accuracy"]
    val_acc = history1.history["val_accuracy"] + history2.history["val_accuracy"]
    loss = history1.history["loss"] + history2.history["loss"]
    val_loss = history1.history["val_loss"] + history2.history["val_loss"]

    phase1_epochs = len(history1.history["accuracy"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(acc, label="Training")
    ax1.plot(val_acc, label="Validation")
    ax1.axvline(x=phase1_epochs, color="red", linestyle="--",
                label="Fine-tuning starts", alpha=0.7)
    ax1.set_title("MobileNetV2 Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)

    # Loss
    ax2.plot(loss, label="Training")
    ax2.plot(val_loss, label="Validation")
    ax2.axvline(x=phase1_epochs, color="red", linestyle="--",
                label="Fine-tuning starts", alpha=0.7)
    ax2.set_title("MobileNetV2 Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("models/saved/training_history_mobilenet.png", dpi=150)
    plt.close()
    print("Training history plot saved!")


# ============================================
# RUN TRAINING
# ============================================
if __name__ == "__main__":
    print("=" * 60)
    print("  MOBILENETV2 EMOTION RECOGNITION TRAINING")
    print("=" * 60)
    model = train_model()
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print(f"  Model saved to: {MODEL_SAVE_PATH}")
    print("=" * 60)