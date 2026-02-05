import librosa
import numpy as np
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

def extract_handcrafted_features(file_path: str):
    """
    Extracts audio features (MFCC, Spectral, ZCR, Chroma) for classification.
    """
    try:
        y, sr = librosa.load(file_path, sr=None)
        
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfccs_mean = np.mean(mfccs, axis=1)

        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
        rolloff_mean = np.mean(rolloff)
        rolloff_std = np.std(rolloff)

        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        centroid_mean = np.mean(centroid)
        centroid_std = np.std(centroid)

        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        zcr_var = np.var(zcr)
        
        chroma = librosa.feature.chroma_cens(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        
        features = np.concatenate([
            mfccs_mean, 
            [rolloff_mean, rolloff_std], 
            [centroid_mean, centroid_std], 
            [zcr_mean, zcr_var],
            chroma_mean
        ])
        
        return features

    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None
