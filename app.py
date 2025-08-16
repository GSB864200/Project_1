from flask import Flask, request, jsonify
import joblib
import numpy as np
from PIL import Image
import io

model = joblib.load('Project_1.joblib')

app = Flask(__name__)

def preprocess_image(image):
    
    img = img.convert('L')
    img = img.resize((28, 28))
    img_arr = np.array(img)
    img_arr = 255 - img_arr
    img_arr = img_arr / 255.0
    img_arr = img.arr.reshape(1, -1)

    return img_arr

def predict_upload():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    img = Image.open(file.stream)

    # Preprocess and predict

    processed = preprocess_image(img)
    prediction = model.predict(processed)[0]
    probs = model.predict_proba(processed)[0]
    confidence = float(np.max(probs) * 100)

    return jsonify({
        "prediction": int(prediction),
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(debug=True) 