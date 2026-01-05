from flask import Flask, request, jsonify
from flask_cors import CORS
import io
import os
import numpy as np
from tensorflow.keras.models import load_model
from model_utils import preprocess_image_bytes, decode_prediction

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'emotion_model.h5')

app = Flask(__name__)
CORS(app)  # 🔥 IMPORTANT

model = load_model(MODEL_PATH)
print("✅ Model loaded:", MODEL_PATH)


@app.route('/')
def home():
    return jsonify({"message": "Emotion Detection API is running!"})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file"}), 400

        file = request.files['image']
        img_bytes = io.BytesIO(file.read())

        x = preprocess_image_bytes(img_bytes)
        preds = model.predict(x)

        label, prob = decode_prediction(preds)

        return jsonify({
            "label": label,
            "confidence": float(prob)
        })

    except Exception as e:
        print("❌ ERROR:", str(e))  # 🔥 shows exact error in terminal
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
