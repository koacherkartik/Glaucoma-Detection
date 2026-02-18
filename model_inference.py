"""
Model Inference Module
Handles image validation, preprocessing, prediction,
confidence scoring, and clinical risk interpretation.
"""

# ==================== IMPORTS ====================
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ==================== CONSTANTS ====================
CLASS_LABELS = ["Glaucoma", "Normal"]
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png")
CONFIDENCE_THRESHOLD = 0.75

# ==================== MODEL LOADING ====================
def load_glaucoma_model(model_path: str):
    """
    Loads the trained glaucoma detection model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file not found")

    return load_model(model_path)

# ==================== INPUT VALIDATION ====================
def is_valid_image(image_path: str) -> bool:
    """
    Validates image existence and format.
    """
    return (
        os.path.exists(image_path)
        and image_path.lower().endswith(ALLOWED_EXTENSIONS)
    )

# ==================== IMAGE PREPROCESSING ====================
def preprocess_image(image_path, target_size=(224, 224)):
    """
    Prepares image for model inference.
    """
    image = load_img(image_path, target_size=target_size)
    image_array = img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    return image_array / 255.0

# ==================== PREDICTION LOGIC ====================
def predict_glaucoma(image_path, model):
    """
    Runs inference and returns structured prediction output.
    """
    if not is_valid_image(image_path):
        raise ValueError("Invalid image format or path")

    image_tensor = preprocess_image(image_path)
    probabilities = model.predict(image_tensor, verbose=0)[0]

    confidence = float(np.max(probabilities))
    label = CLASS_LABELS[int(np.argmax(probabilities))]

    risk_level = (
        "High Risk"
        if label == "Glaucoma" and confidence >= CONFIDENCE_THRESHOLD
        else "Low Risk"
    )

    return {
        "prediction": label,
        "confidence_percent": round(confidence * 100, 2),
        "risk_level": risk_level
    }

# ==================== EXPLAINABILITY HOOK ====================
def explain_prediction():
    """
    Placeholder for explainability methods
    (Grad-CAM / saliency maps) for future clinical use.
    """
    pass
