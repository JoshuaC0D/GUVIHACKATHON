import os
import glob
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from features import extract_handcrafted_features

DATA_DIR = "dataset"
REAL_DIR = os.path.join(DATA_DIR, "real")
FAKE_DIR = os.path.join(DATA_DIR, "fake")
MODEL_PATH = "voice_detector_rf.pkl"

def load_data():
    real_files = glob.glob(os.path.join(REAL_DIR, "*.wav")) + glob.glob(os.path.join(REAL_DIR, "*.mp3"))
    fake_files = glob.glob(os.path.join(FAKE_DIR, "*.wav")) + glob.glob(os.path.join(FAKE_DIR, "*.mp3"))
    
    user_fake_dir = os.path.join(DATA_DIR, "user_ai")
    user_fake_files = glob.glob(os.path.join(user_fake_dir, "*.wav")) + glob.glob(os.path.join(user_fake_dir, "*.mp3"))
    
    if user_fake_files:
        print(f"Found {len(user_fake_files)} user-provided AI samples.")
        fake_files.extend(user_fake_files * 20)
    
    X = []
    y = []
    
    print("Extracting features...")
    
    for f in real_files:
        feats = extract_handcrafted_features(f)
        if feats is not None:
            X.append(feats)
            y.append(0)
            
    for f in fake_files:
        feats = extract_handcrafted_features(f)
        if feats is not None:
            X.append(feats)
            y.append(1)
            
    return np.array(X), np.array(y)

def train_rf():
    X, y = load_data()
    
    if len(X) == 0:
        print("No features extracted. Check data directories or audio format.")
        return

    n_real = len(X[y==0])
    n_fake = len(X[y==1])
    
    print(f"Real: {n_real}, Fake: {n_fake}")
    
    if n_real > 0 and n_fake > 0:
        if n_real < n_fake:
            diff = n_fake - n_real
            indices = np.where(y == 0)[0]
            if len(indices) > 0:
                extra_indices = np.random.choice(indices, diff, replace=True)
                X_extra = X[extra_indices]
                y_extra = y[extra_indices]
                X = np.concatenate([X, X_extra])
                y = np.concatenate([y, y_extra])
        
    print(f"Balanced Dataset Size: {len(X)} samples.")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    
    print("Training Random Forest...")
    clf.fit(X_train, y_train)
    
    print("Evaluating...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Validation Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["Human", "AI"]))
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_rf()
