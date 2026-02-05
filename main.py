from fastapi import FastAPI, HTTPException, Header, Depends
from pydantic import BaseModel
import pickle
import os
import uvicorn
import numpy as np
from features import extract_handcrafted_features
from utils import base64_to_file

app = FastAPI(title="AI Voice Detection API (Random Forest)")

MODEL_PATH = "voice_detector_rf.pkl"
model = None

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("Random Forest Model loaded successfully.")
else:
    print("Warning: Model file not found. Ensure train_rf.py is run first.")

API_KEY = "hackathon-secret-key"

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

from pydantic import BaseModel, Field

class AudioRequest(BaseModel):
    language: str
    audio_format: str = Field(..., alias="audioFormat")
    audio_base64: str = Field(..., alias="audioBase64")
    
    class Config:
        populate_by_name = True

@app.post("/detect")
async def detect_voice(request: AudioRequest, api_key: str = Depends(verify_api_key)):
    temp_file = None
    if model is None:
        raise HTTPException(status_code=503, detail="Model undetermined or not loaded.")

    try:
        temp_file = base64_to_file(request.audio_base64)
        
        features = extract_handcrafted_features(temp_file)
        
        if features is None:
            raise HTTPException(status_code=400, detail="Could not extract features from audio.")
        
        features_reshaped = features.reshape(1, -1)
        
        prediction = model.predict(features_reshaped)[0]
        probabilities = model.predict_proba(features_reshaped)[0]
        
        confidence = probabilities[1] if prediction == 1 else probabilities[0]
        classification = "AI_GENERATED" if prediction == 1 else "HUMAN"
        
        explanation = []
        if classification == "AI_GENERATED":
            if features[21] < 500:
                explanation.append("Abrupt high-frequency cutoff detected.")
            
            if features[25] < 0.005: 
                explanation.append("Unnaturally stable pitch (robotic artifacts).")
                
            if not explanation:
                explanation.append("Anomalous vocal texture detected via MFCC analysis.")
                
            explain_str = " | ".join(explanation)
            print(f"[EXPLAINABILITY] {explain_str}")
        else:
            explain_str = "Natural vocal frequencies and variance detected."

        return {
            "classification": classification,
            "confidence": float(confidence),
            "explanation": explain_str
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
        
    finally:
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
