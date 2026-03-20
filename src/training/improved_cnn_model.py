"""
IMPROVED CNN Model for Facial Emotion Recognition
==================================================
Upgrades over the basic CNN:
1. ResNet-style skip connections (helps deeper networks learn better)
2. Class balancing (fixes the problem of too many "happy" and too few "disgust" images)
3. Better augmentation and regularization
4. Learning rate scheduling with warm-up

Target: 80%+ accuracy on FER-2013
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization, Activation, Add,
    MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, LearningRateScheduler
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2

# ============================================
# CONFIGURATION
# ============================================
NUM_CLASSES = 7
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 100          # More epochs with early stopping
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4   # L2 regularization
DATA_DIR = "data/raw"
MODEL_SAVE_PATH = "models/saved/improved_cnn_model.keras"


# ============================================
# 1. RESNET-STYLE BUILDING BLOCKS
# ============================================
def residual_block(x, filters, stride=1, downsample=False):
    """
    A ResNet-style residual block with skip connection.

    Why skip connections help:
    In a normal CNN, information passes through layers one by one.
    If the network is deep, the signal gets weaker (vanishing gradients).
    Skip connections let information "jump over" layers, so the network
    can be deeper without losing information.

    Think of it like a highway exit:
    - Main road: goes through all the processing
    - Skip connection: a shortcut that preserves the original signal
    - Output: main road + shortcut combined
    """
    shortcut = x

    # First conv layer
    x = Conv2D(filters, (3, 3), strides=stride, padding="same",
               kernel_regularizer=l2(WEIGHT_DECAY), use_bias=False)(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    # Second conv layer
    x = Conv2D(filters, (3, 3), strides=1, padding="same",
               kernel_regularizer=l2(WEIGHT_DECAY), use_bias=False)(x)
    x = BatchNormalization()(x)

    # If dimensions changed, adjust the shortcut
    if downsample:
        shortcut = Conv2D(filters, (1, 1), strides=stride, padding="same",
                          kernel_regularizer=l2(WEIGHT_DECAY), use_bias=False)(shortcut)
        shortcut = BatchNormalization()(shortcut)

    # ADD the shortcut (this is the "skip connection")
    x = Add()([x, shortcut])
    x = Activation("relu")(x)

    return x


def build_improved_cnn():
    """
    Build an improved CNN with ResNet-style skip connections.

    Architecture:
    - Input (48x48x1)
    - Initial Conv (64 filters)
    - ResBlock 1: 64 filters x2
    - ResBlock 2: 128 filters x2 (downsample)
    - ResBlock 3: 256 filters x2 (downsample)
    - ResBlock 4: 512 filters x2 (downsample)
    - Global Average Pooling
    - Dense layers with dropout
    - Output (7 emotions)
    """
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    # Initial convolution
    x = Conv2D(64, (7, 7), strides=1, padding="same",
               kernel_regularizer=l2(WEIGHT_DECAY), use_bias=False)(inputs)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    # ResNet blocks (progressively more filters, with downsampling)
    # Block 1: 64 filters, no downsampling
    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = Dropout(0.2)(x)

    # Block 2: 128 filters, downsample (48x48 -> 24x24)
    x = residual_block(x, 128, stride=2, downsample=True)
    x = residual_block(x, 128)
    x = Dropout(0.2)(x)

    # Block 3: 256 filters, downsample (24x24 -> 12x12)
    x = residual_block(x, 256, stride=2, downsample=True)
    x = residual_block(x, 256)
    x = Dropout(0.3)(x)

    # Block 4: 512 filters, downsample (12x12 -> 6x6)
    x = residual_block(x, 512, stride=2, downsample=True)
    x = residual_block(x, 512)
    x = Dropout(0.3)(x)

    # Global Average Pooling (better than Flatten - reduces overfitting)
    x = GlobalAveragePooling2D()(x)

    # Classification head
    x = Dense(256, kernel_regularizer=l2(WEIGHT_DECAY))(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.5)(x)

    x = Dense(128, kernel_regularizer=l2(WEIGHT_DECAY))(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Dropout(0.4)(x)

    outputs = Dense(NUM_CLASSES, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs)
    return model


# ============================================
# 2. CLASS BALANCING
# ============================================
def compute_class_weights(train_generator):
    """
    FER-2013 has imbalanced classes:
    - "Happy" has ~8,000 images
    - "Disgust" has only ~500 images

    Without balancing, the model just predicts "Happy" for everything
    because it appears most often. Class weights tell the model:
    "Pay MORE attention to rare classes like Disgust"

    Example weights:
    - Happy (common):  weight = 0.5 (learn less from these)
    - Disgust (rare):  weight = 5.0 (learn more from these)
    """
    # Count images per class
    class_counts = Counter(train_generator.classes)
    total = sum(class_counts.values())
    n_classes = len(class_counts)

    print("\nClass distribution:")
    print("-" * 40)

    class_weights = {}
    for cls_id in sorted(class_counts.keys()):
        count = class_counts[cls_id]
        # Formula: total / (n_classes * count_of_this_class)
        weight = total / (n_classes * count)
        class_weights[cls_id] = weight

        class_name = list(train_generator.class_indices.keys())[cls_id]
        bar = "█" * int(count / 200)
        print(f"  {class_name:10s}: {count:5d} images  weight={weight:.2f}  {bar}")

    print("-" * 40)
    return class_weights


# ============================================
# 3. ENHANCED DATA AUGMENTATION
# ============================================
def create_data_generators():
    """
    Stronger augmentation than the basic version:
    - More rotation (20 degrees vs 15)
    - More shifting
    - Zoom range
    - Brightness changes
    - These create "virtual" new training images from existing ones
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=[0.7, 1.3],
        shear_range=0.1,
        fill_mode="nearest",
        validation_split=0.15    # 15% validation (more training data)
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    print("Loading training data with enhanced augmentation...")
    train_gen = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42
    )

    print("Loading validation data...")
    val_gen = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42
    )

    print("Loading test data...")
    test_gen = test_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "test"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_gen, val_gen, test_gen


# ============================================
# 4. LEARNING RATE SCHEDULE WITH WARM-UP
# ============================================
def warmup_cosine_schedule(epoch, lr):
    """
    Warm-up + Cosine Annealing:
    - First 5 epochs: slowly increase LR (warm-up)
    - After that: gradually decrease using cosine curve
    
    This helps the model:
    - Not explode at the start (warm-up)
    - Fine-tune carefully at the end (cosine decay)
    """
    warmup_epochs = 5
    if epoch < warmup_epochs:
        return LEARNING_RATE * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / (EPOCHS - warmup_epochs)
        return LEARNING_RATE * 0.5 * (1 + np.cos(np.pi * progress))


# ============================================
# 5. TRAINING
# ============================================
def train_improved_model():
    """Train the improved CNN model"""

    print("=" * 60)
    print("  IMPROVED CNN - EMOTION RECOGNITION")
    print("  ResNet blocks + Class balancing + Better augmentation")
    print("=" * 60)

    # Load data
    train_gen, val_gen, test_gen = create_data_generators()

    # Compute class weights for balancing
    class_weights = compute_class_weights(train_gen)

    # Build model
    print("\nBuilding improved CNN with ResNet blocks...")
    model = build_improved_cnn()
    model.summary()

    # Compile
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    total_params = model.count_params()
    print(f"\nTotal parameters: {total_params:,}")

    # Callbacks
    callbacks = [
        # Save best model
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        # Stop if no improvement for 15 epochs
        EarlyStopping(
            monitor="val_accuracy",
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        # Reduce LR if stuck
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1
        ),
        # Warm-up + cosine schedule
        LearningRateScheduler(warmup_cosine_schedule, verbose=0)
    ]

    # Train!
    print("\n" + "=" * 60)
    print("  TRAINING STARTED")
    print(f"  Max epochs: {EPOCHS}")
    print(f"  With class weights: YES (balancing rare emotions)")
    print(f"  With warm-up: YES (5 epoch warm-up)")
    print("=" * 60 + "\n")

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights,   # THIS is where class balancing happens
        verbose=1
    )

    # Evaluate
    print("\n" + "=" * 60)
    print("  EVALUATING ON TEST DATA")
    print("=" * 60)

    test_loss, test_accuracy = model.evaluate(test_gen)
    print(f"\n  Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"  Test Loss:     {test_loss:.4f}")

    # Compare with previous models
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON")
    print("=" * 60)
    print(f"  Basic CNN:      68.14%")
    print(f"  MobileNetV2:    39.62%")
    print(f"  Improved CNN:   {test_accuracy * 100:.2f}%")
    if test_accuracy > 0.6814:
        print(f"  Improvement:    +{(test_accuracy - 0.6814) * 100:.2f}% over basic CNN!")
    print("=" * 60)

    # Save training plot
    plot_training_history(history)

    return model, history


def plot_training_history(history):
    """Save training history plots"""

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"], label="Training", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Validation", linewidth=2)
    axes[0].set_title("Improved CNN - Accuracy", fontsize=12)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"], label="Training", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Validation", linewidth=2)
    axes[1].set_title("Improved CNN - Loss", fontsize=12)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Learning Rate
    if "lr" in history.history:
        axes[2].plot(history.history["lr"], linewidth=2, color="green")
        axes[2].set_title("Learning Rate Schedule", fontsize=12)
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Learning Rate")
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, "LR data not available",
                     ha="center", va="center", fontsize=12)

    plt.tight_layout()
    plt.savefig("models/saved/training_history_improved.png", dpi=150)
    plt.close()
    print("\nTraining history plot saved!")


# ============================================
# RUN
# ============================================
if __name__ == "__main__":
    model, history = train_improved_model()
    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print(f"  Model saved to: {MODEL_SAVE_PATH}")
    print("  You can now use this model in realtime_detector.py")
    print("  Just change MODEL_PATH to:")
    print(f'  MODEL_PATH = "{MODEL_SAVE_PATH}"')
    print("=" * 60)