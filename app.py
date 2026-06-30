import os
import json
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from PIL import Image

# ===================================================
# CONFIG
# ===================================================

IMG_SIZE = (224,224)

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ===================================================
# LOAD MODEL
# ===================================================

print("Loading model...")

model = tf.keras.models.load_model(
    "plant_disease_model.keras"
)

print("Model Loaded")

# ===================================================
# LOAD CLASS
# ===================================================

with open("class_names.json","r") as f:

    class_names = json.load(f)

# ===================================================
# LOAD INFO
# ===================================================

with open("disease_info.json","r") as f:

    disease_info = json.load(f)

# ===================================================
# APP
# ===================================================

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ===================================================
# PREPROCESS
# ===================================================

def preprocess(image_path):

    image = Image.open(image_path)

    image = image.convert("RGB")

    image = image.resize(IMG_SIZE)

    image = np.array(image)

    image = image.astype("float32")

    image = np.expand_dims(image,0)

    return image

# ===================================================
# ROUTE
# ===================================================

@app.route("/predict", methods=["POST"])

def predict():

    if "image" not in request.files:

        return jsonify({

            "error":"No image"

        })

    file = request.files["image"]

    path = os.path.join(

        app.config["UPLOAD_FOLDER"],

        file.filename

    )

    file.save(path)

    img = preprocess(path)

    prediction = model.predict(img)

    idx = np.argmax(prediction)

    confidence = float(

        prediction[0][idx] * 100

    )

    disease = class_names[idx]

    info = disease_info[disease]

    os.remove(path)

    return jsonify({

        "class":info["name"],

        "confidence":round(confidence,2),

        "description":info["description"],

        "solution":info["solution"]

    })

# ===================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )