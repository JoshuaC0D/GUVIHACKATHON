import requests
import base64
import json
import os
import time

API_URL = "http://localhost:8000/detect"
API_KEY = "hackathon-secret-key"

def get_base64_audio(filepath):
    with open(filepath, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def test_prediction(filepath, expected_label):
    if not os.path.exists(filepath):
        print(f"Skipping {filepath} (Not found)")
        return
        
    print(f"Testing {filepath} (Expected: {expected_label})...")
    b64_audio = get_base64_audio(filepath)
    
    payload = {
        "language": "english", # arbitrary for this model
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
            print(f"Result: {result}")
            # Check if classification matches strict expectation? 
            # Or just print it.
        else:
            print(f"Error: {response.status_code} - {response.text}")
    except Exception as e:
        print(f"Request Failed: {e}")

if __name__ == "__main__":
    # Wait for server to start
    print("Waiting for API to start...")
    time.sleep(5) 
    
    # Pick one real and one fake
    real_sample = "dataset/real/human_libri_libri1_0.wav"
    fake_sample = "dataset/fake/english_fake_0.mp3"
    
    test_prediction(real_sample, "HUMAN")
    test_prediction(fake_sample, "AI_GENERATED")
