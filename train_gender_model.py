import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

# ----------------------------------
# Dataset Path
# ----------------------------------

dataset_path = r"C:\Users\rahul\OneDrive\Desktop\SUMMER DA\CNN\UTKFace"

if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Dataset folder not found: {dataset_path}"
    )

print("Loading dataset...")

images = []
labels = []

# ----------------------------------
# Read Images and Labels
# ----------------------------------

for filename in os.listdir(dataset_path):

    try:
        parts = filename.split("_")

        # Gender is the second value
        gender = int(parts[1])

        img_path = os.path.join(
            dataset_path,
            filename
        )

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(
            img,
            (128, 128)
        )

        images.append(img)
        labels.append(gender)

    except:
        continue

print("Images Loaded:", len(images))

# ----------------------------------
# Prepare Data
# ----------------------------------

X = np.array(images, dtype="float32") / 255.0
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----------------------------------
# CNN Model
# ----------------------------------

model = Sequential()

model.add(
    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(128, 128, 3)
    )
)

model.add(MaxPooling2D((2, 2)))

model.add(
    Conv2D(
        64,
        (3, 3),
        activation="relu"
    )
)

model.add(MaxPooling2D((2, 2)))

model.add(
    Conv2D(
        128,
        (3, 3),
        activation="relu"
    )
)

model.add(MaxPooling2D((2, 2)))

model.add(Flatten())

model.add(
    Dense(
        128,
        activation="relu"
    )
)

model.add(Dropout(0.5))

model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)

# ----------------------------------
# Compile Model
# ----------------------------------

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# ----------------------------------
# Train Model
# ----------------------------------

model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ----------------------------------
# Save Model
# ----------------------------------

os.makedirs(
    "models",
    exist_ok=True
)

model.save(
    "models/gender_model.h5"
)

print("\nGender Model Saved Successfully!")