import os
import cv2
import pickle
import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

images = []
labels = []
label_map = {}

dataset_path = "dataset"

people = os.listdir(dataset_path)

for idx, person in enumerate(people):

    label_map[idx] = person

    folder = os.path.join(dataset_path, person)

    for img_name in os.listdir(folder):

        img = cv2.imread(
            os.path.join(folder, img_name)
        )

        img = cv2.resize(img, (128,128))

        images.append(img)
        labels.append(idx)

X = np.array(images)/255.0
y = to_categorical(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = Sequential()

model.add(
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(128,128,3)
    )
)

model.add(MaxPooling2D(2,2))

model.add(
    Conv2D(64,(3,3),activation='relu')
)

model.add(MaxPooling2D(2,2))

model.add(
    Conv2D(128,(3,3),activation='relu')
)

model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(256,activation='relu'))

model.add(Dropout(0.5))

model.add(
    Dense(
        len(people),
        activation='softmax'
    )
)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test,y_test)
)

os.makedirs("models", exist_ok=True)

model.save("models/face_model.h5")

with open(
    "models/face_labels.pkl",
    "wb"
) as f:
    pickle.dump(label_map, f)

print("Face Model Saved")