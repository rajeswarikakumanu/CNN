from flask import Flask, render_template, request
import cv2
import numpy as np
import pickle
import os

from tensorflow.keras.models import load_model

app = Flask(__name__)

face_model = load_model(
    "models/face_model.h5"
)

gender_model = load_model(
    "models/gender_model.h5"
)

with open(
    "models/face_labels.pkl",
    "rb"
) as f:
    labels = pickle.load(f)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    file = request.files["image"]

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    img = cv2.imread(filepath)

    img = cv2.resize(img,(128,128))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    face_pred = face_model.predict(img)

    person_id = np.argmax(face_pred)

    person_name = labels[person_id]

    face_acc = np.max(face_pred) * 100

    gender_pred = gender_model.predict(img)[0][0]

    gender = (
        "Female"
        if gender_pred > 0.5
        else "Male"
    )

    return render_template(
        "index.html",
        image=file.filename,
        name=person_name,
        gender=gender,
        accuracy=round(face_acc,2)
    )

if __name__ == "__main__":
    app.run(debug=True)