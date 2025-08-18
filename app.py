from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from PIL import Image
import io
import os
import logging

app = Flask(__name__)
CORS(app)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model
try:
    model = joblib.load('Project_1.joblib')
    logger.info("Model loaded successfully")
except FileNotFoundError:
    logger.error("Model file not found. Make sure Project_1.joblib is in the same directory.")
    model = None
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None

def preprocess_image(image):
    """Preprocess image for MNIST prediction"""
    try:
        # Convert to grayscale
        img = image.convert('L')
        
        # Resize to 28x28
        img = img.resize((28, 28), Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        img_arr = np.array(img)
        
        # Invert colors (MNIST expects white digits on black background)
        img_arr = 255 - img_arr
        
        # Normalize to 0-1 range
        img_arr = img_arr / 255.0
        
        # Reshape for model input
        img_arr = img_arr.reshape(1, -1)
        
        return img_arr
    except Exception as e:
        logger.error(f"Error in preprocessing: {e}")
        raise

def is_valid_image(file):
    """Check if uploaded file is a valid image"""
    try:
        img = Image.open(file.stream)
        img.verify()  # Verify image integrity
        file.stream.seek(0)  # Reset stream position
        return True
    except Exception:
        return False

@app.route('/')
def home():
    """Health check endpoint"""
    if model is None:
        return jsonify({
            "status": "error",
            "message": "Flask app is running, but model is not loaded."
        }), 500
    return jsonify({
        "status": "success",
        "message": "Flask app is running and model is loaded successfully!"
    })

@app.route('/predict', methods=['POST'])
def predict_upload():
    """Handle digit prediction from uploaded image"""
    
    # Check if model is loaded
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
    
    # Check if file is in request
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    
    # Check if file is selected
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    # Validate file type
    if not is_valid_image(file):
        return jsonify({"error": "Invalid image file"}), 400

    try:
        # Open and process image
        img = Image.open(file.stream)
        processed = preprocess_image(img)
        
        # Make prediction
        prediction = model.predict(processed)[0]
        probabilities = model.predict_proba(processed)[0]
        confidence = float(np.max(probabilities) * 100)
        
        # Log prediction for monitoring
        logger.info(f"Prediction made: {prediction} with {confidence:.1f}% confidence")
        
        return jsonify({
            "prediction": int(prediction),
            "confidence": round(confidence, 2),
            "probabilities": probabilities.tolist()  # Optional: all class probabilities
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": "Error processing image"}), 500

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({"error": "File too large"}), 413

@app.errorhandler(500)
def internal_error(e):
    """Handle internal server errors"""
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    logger.info("Starting Flask app...")
    logger.info("Server will run on http://127.0.0.1:5000")
    logger.info("Make sure Project_1.joblib is in the same directory")
    
    # Set max file size (16MB)
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    
    app.run(debug=True, host='127.0.0.1', port=5000)