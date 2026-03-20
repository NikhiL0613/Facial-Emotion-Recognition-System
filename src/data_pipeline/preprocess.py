import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATA_DIR = "data/raw"
IMG_SIZE = 48
BATCH_SIZE = 64
SEED = 42

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.1,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

def load_data():
    print("Loading training data...")
    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=SEED
    )

    print("Loading validation data...")
    val_generator = train_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=SEED
    )

    print("Loading test data...")
    test_generator = test_datagen.flow_from_directory(
        os.path.join(DATA_DIR, "test"),
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    print(f"\nTraining samples:   {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Test samples:       {test_generator.samples}")
    print(f"Classes: {list(train_generator.class_indices.keys())}")

    return train_generator, val_generator, test_generator

if __name__ == "__main__":
    train_gen, val_gen, test_gen = load_data()
    print("\nData pipeline ready!")
