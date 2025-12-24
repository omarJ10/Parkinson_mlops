from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import os
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, numpy2ri, conversion
from model_pipeline import setup_r_environment, load_pipeline, predict_rlt, preprocess_single_input

app = Flask(__name__)

# Global variables for model and transformers
model = None
scaler = None
poly = None
pca = None

# Feature names in order
FEATURE_NAMES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)", 
    "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP", 
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", 
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", 
    "spread1", "spread2", "D2", "PPE"
]

def initialize_model():
    global model, scaler, poly, pca
    if model is None:
        try:
            print("Initializing R environment...")
            setup_r_environment()
            print("Loading model pipeline...")
            model, scaler, poly, pca = load_pipeline("models")
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            import traceback
            traceback.print_exc()
            print("Please run 'make run' first to train the model.")

@app.route('/')
def home():
    return render_template('index.html', features=FEATURE_NAMES)

@app.route('/predict', methods=['POST'])
def predict_api():
    initialize_model()
    if model is None:
        return jsonify({'error': 'Model not loaded. Train model first.'}), 500
    
    try:
        data = request.get_json()
        features = [float(data[f]) for f in FEATURE_NAMES]
        
        # Preprocess
        X_processed = preprocess_single_input(features, scaler, poly, pca)
        
        # Predict
        prediction = predict_rlt(model, X_processed)[0]
        
        result = "Parkinson's Detected" if prediction == 1 else "Healthy"
        
        return jsonify({
            'prediction': int(prediction),
            'result': result
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict_ui', methods=['POST'])
def predict_ui():
    initialize_model()
    if model is None:
        return render_template('result.html', error="Model not loaded. Please train the model first.")
    
    try:
        # Extract features from form
        features = [float(request.form[f]) for f in FEATURE_NAMES]
        
        # Preprocess
        X_processed = preprocess_single_input(features, scaler, poly, pca)
        
        # Predict
        prediction = predict_rlt(model, X_processed)[0]
        
        result = "Parkinson's Detected" if prediction == 1 else "Healthy"
        color = "red" if prediction == 1 else "green"
        
        return render_template('result.html', prediction=result, color=color)
    except Exception as e:
        return render_template('result.html', error=str(e))

if __name__ == '__main__':
    import sys
    # Initialize on startup
    initialize_model()
    # Get port from command line or use default
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    # Run without debug mode in production to avoid threading issues
    # For development, use debug=False or run with `flask run --no-reload`
    print(f"\n=== Starting Flask server on port {port} ===\n")
    app.run(debug=False, host='0.0.0.0', port=port)
