import argparse
import requests
import base64
import os
import json
import pickle
import numpy as np
from features import extract_handcrafted_features

API_URL = "http://localhost:8000/detect"
API_KEY = "hackathon-secret-key"

def get_base64_audio(filepath):
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def predict_remote(filepath, language="english", simple_mode=False):
    if not os.path.exists(filepath):
        if not simple_mode: print(f"Error: File '{filepath}' not found.")
        return

    if not simple_mode: print(f"Processing (API): {filepath}...")
    try:
        b64_audio = get_base64_audio(filepath)
    except Exception as e:
        if not simple_mode: print(f"Error reading file: {e}")
        return

    payload = {
        "language": language,
        "audio_format": "wav",
        "audio_base64": b64_audio
    }
    
    headers = {
        "x-api-key": API_KEY,
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.post(API_URL, json=payload, headers=headers)
        if response.status_code == 200:
            result = response.json()
            if simple_mode:
                print(result['classification'])
            else:
                print("\n--- Prediction Result (API) ---")
                print(f"File: {os.path.basename(filepath)}")
                print(f"Classification: {result['classification']}")
                print(f"Confidence: {result['confidence']:.4f}")
                print(f"Explanation: {result['explanation']}")
                print("------------------------------")
        else:
            if not simple_mode: print(f"Error: {response.status_code} - {response.text}")
    except Exception as e:
        if not simple_mode: print(f"Request Failed: {e}")

def predict_local(filepath, simple_mode=False):
    if not simple_mode: print(f"Loading Random Forest model locally...")
    
    MODEL_PATH = "voice_detector_rf.pkl"
    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found. Train the model first using train_rf.py")
        return None

    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

    if not os.path.exists(filepath):
        print(f"Error: File '{filepath}' not found.")
        return None

    features = extract_handcrafted_features(filepath)
    if features is None:
        print("Error: Could not extract features.")
        return None
    
    features_reshaped = features.reshape(1, -1)
    
    prediction = model.predict(features_reshaped)[0]
    probabilities = model.predict_proba(features_reshaped)[0]
    
    confidence = probabilities[1] if prediction == 1 else probabilities[0]
    classification = "AI_GENERATED" if prediction == 1 else "HUMAN"
    
    explanation = []
    if classification == "AI_GENERATED":
        if features[21] < 500: explanation.append("Abrupt high-frequency cutoff detected.")
        if features[25] < 0.005: explanation.append("Unnaturally stable pitch (robotic artifacts).")
        if not explanation: explanation.append("Anomalous vocal texture detected via MFCC analysis.")
        explain_str = " | ".join(explanation)
    else:
        explain_str = "Natural vocal frequencies and variance detected."
    
    return {
        "classification": classification,
        "confidence": confidence,
        "explanation": explain_str
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Voice Detector CLI")
    parser.add_argument("file", help="Path to the audio file to test")
    parser.add_argument("--lang", default="english", help="Language of the audio (optional)")
    parser.add_argument("--simple", action="store_true", help="Output only the classification result")
    parser.add_argument("--local", action="store_true", help="Run locally without API server")
    
    args = parser.parse_args()
    
    if args.local:
        result = predict_local(args.file, args.simple)
        if result:
            if args.simple:
                print(result['classification'])
            else:
                print("\n--- Local Prediction Result (Random Forest) ---")
                print(f"File: {os.path.basename(args.file)}")
                print(f"Classification: {result['classification']}")
                print(f"Confidence: {result['confidence']:.4f}")
                print(f"Explanation: {result['explanation']}")
                print("-----------------------------------------------")
    else:
        predict_remote(args.file, args.lang, args.simple)
