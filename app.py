import os
import numpy as np
from io import BytesIO
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import model_from_json
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.optimizers import Adam

# Global variables
img_width, img_height = 299, 299  # Default size for InceptionV3
num_classes = 5  # Adjust based on your dataset

# Flask app setup
app = Flask(__name__, template_folder="templates", static_folder="static")

# Load the model once when the app starts
json_file = "inceptionv3_model.json"
weights_file = "inceptionv3_weights.h5"

def load_trained_model(json_file, weights_file):
    """Loads the trained model from JSON and weights files."""
    with open(json_file, 'r') as json_f:
        loaded_model_json = json_f.read()
    model = model_from_json(loaded_model_json)
    model.load_weights(weights_file)
    
    # Compile model with lower learning rate and prevent overfitting
    model.compile(optimizer=Adam(learning_rate=0.00005), loss="categorical_crossentropy", metrics=["accuracy"])
    return model

# Load trained model
try:
    model = load_trained_model(json_file, weights_file)
    assert model.input_shape == (None, img_width, img_height, 3), "Model input shape mismatch!"
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None  # Prevents Flask from crashing if model fails to load

@app.route('/')
def home():
    """Serves the frontend (index.html)."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image upload and prediction."""
    if model is None:
        return jsonify({"error": "Model failed to load. Check server logs."})

    if 'file' not in request.files:
        return jsonify({"error": "No file part"})

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No selected file"})

    try:
        # Convert FileStorage to BytesIO before loading image
        img = image.load_img(BytesIO(file.read()), target_size=(img_width, img_height))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        # Make prediction
        predictions = model.predict(x)
        class_probabilities = predictions[0].tolist()  # Convert to list
        predicted_class = np.argmax(predictions, axis=1)[0]

        # Debugging output
        print("🔍 Raw Predictions:", predictions)
        print("🔢 Class Probabilities:", {i: round(prob, 4) for i, prob in enumerate(class_probabilities)})
        print("🎯 Predicted Class:", predicted_class)

        return jsonify({
            "predicted_class": int(predicted_class),
            "class_probabilities": class_probabilities
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
