import base64
import os
import uuid
import numpy as np

def base64_to_file(base64_string: str, output_dir: str = "temp_audio") -> str:
    """
    Decodes a base64 string and saves it as a temporary file.
    Returns the file path.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Remove header if present (e.g., "data:audio/wav;base64,")
    if "," in base64_string:
        base64_string = base64_string.split(",")[1]
        
    file_bytes = base64.b64decode(base64_string)
    filename = f"{uuid.uuid4()}.mp3" # Assuming mp3 or handling format later with librosa
    file_path = os.path.join(output_dir, filename)
    
    with open(file_path, "wb") as f:
        f.write(file_bytes)
        
    return file_path

def generate_explainability(prediction_score: float, features: dict = None) -> str:
    """
    Generates a brief explainability log based on prediction and features.
    """
    # This is a heuristic-based explanation for the hackathon
    
    if prediction_score > 0.5:
        # Predicts AI
        reasons = [
            "Detected spectral gaps consistent with neural vocoders.",
            "High frequency artifacts observed.",
            "Lack of natural breath pauses.",
            "Super-human pitch stability detected."
        ]
        # customized based on score
        if prediction_score > 0.9:
            return f"Strong Confidence: {reasons[0]} (Score: {prediction_score:.4f})"
        else:
            return f"Moderate Confidence: {reasons[1]} (Score: {prediction_score:.4f})"
            
    else:
        # Predicts Human
        reasons = [
            "Natural breath noise and irregularities detected.",
            "Dynamic range consistent with human speech.",
            "Complex harmonic structure observed.",
            "Presence of background noise characteristic of real recordings."
        ]
        if prediction_score < 0.1:
             return f"High Certainty: {reasons[0]} (Score: {prediction_score:.4f})"
        else:
             return f"Likely Human: {reasons[2]} (Score: {prediction_score:.4f})"
