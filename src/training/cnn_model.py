import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    Flatten, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from data_pipeline.preprocess import load_data

NUM_CLASSES = 7
IMG_SIZE = 48
EPOCHS = 50
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = "models/saved/cnn_emotion_model.keras"

def build_cnn_model():
    model = Sequential([
        Conv2D(64, (3,3), activation="relu", padding="same",
               input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Conv2D(256, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(256, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Conv2D(512, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(512, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Flatten(),
        Dense(512, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def train_model():
    print("Loading data...")
    train_gen, val_gen, test_gen = load_data()

    print("Building CNN model...")
    model = build_cnn_model()
    model.summary()

    os.makedirs("models/saved", exist_ok=True)

    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=5, min_lr=1e-7, verbose=1),
        ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_accuracy",
                        save_best_only=True, verbose=1)
    ]

    print("\nStarting training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    print("\nEvaluating on test data...")
    test_loss, test_accuracy = model.evaluate(test_gen)
    print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history["accuracy"], label="Training")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True)
    ax2.plot(history.history["loss"], label="Training")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig("models/saved/training_history_cnn.png", dpi=150)
    plt.close()
    print("Training history plot saved!")

    return model, history

if __name__ == "__main__":
    model, history = train_model()
    print("\nTraining complete! Model saved to:", MODEL_SAVE_PATH)
