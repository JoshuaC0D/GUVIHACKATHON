import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from features import extract_features
from model import VoiceDetectorCNN
import numpy as np
from sklearn.model_selection import train_test_split

DATA_DIR = "dataset"
REAL_DIR = os.path.join(DATA_DIR, "real")
FAKE_DIR = os.path.join(DATA_DIR, "fake")
MODEL_PATH = "voice_detector.pth"

class VoiceDataset(Dataset):
    def __init__(self, files, labels):
        self.files = files
        self.labels = labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        label = self.labels[idx]
        
        # Extract features
        features = extract_features(file_path)
        
        # If extraction failed (None) or wrong shape, handling it is tricky in __getitem__ 
        # For simplicity in this script, we assume features are valid or we return a zero tensor
        if features is None:
            features = torch.zeros((1, 128, 130))
            
        return features, torch.tensor(label, dtype=torch.float32)

def load_data_paths():
    real_files = glob.glob(os.path.join(REAL_DIR, "*.wav")) + glob.glob(os.path.join(REAL_DIR, "*.mp3"))
    
    # Generic Fakes
    fake_files = glob.glob(os.path.join(FAKE_DIR, "*.wav")) + glob.glob(os.path.join(FAKE_DIR, "*.mp3"))
    
    # User-provided Hard Fakes (High Priority)
    user_fake_dir = os.path.join(DATA_DIR, "user_ai")
    user_fake_files = glob.glob(os.path.join(user_fake_dir, "*.wav")) + glob.glob(os.path.join(user_fake_dir, "*.mp3"))
    
    if user_fake_files:
        print(f"Found {len(user_fake_files)} user-provided AI samples. Boosting importance!")
        # Oversample user fakes heavily (e.g., 20x) to force the model to learn them
        fake_files.extend(user_fake_files * 20)
    
    if not real_files or not fake_files:
        print(f"Warning: Data imbalance or missing. Real: {len(real_files)}, Fake: {len(fake_files)}")
        if not real_files and not fake_files:
             return [], []
             
    # Balancing: storage efficient oversampling
    if len(real_files) > 0 and len(fake_files) > 0:
        if len(real_files) < len(fake_files):
            # Oversample Real
            factor = len(fake_files) // len(real_files) + 1
            real_files = (real_files * factor)[:len(fake_files)]
        elif len(fake_files) < len(real_files):
            # Oversample Fake
             factor = len(real_files) // len(fake_files) + 1
             fake_files = (fake_files * factor)[:len(real_files)]
    
    print(f"Balanced Dataset: Real: {len(real_files)}, Fake: {len(fake_files)}")
             
    files = real_files + fake_files
    # Label 0: Human, Label 1: AI
    labels = [0] * len(real_files) + [1] * len(fake_files)
    
    return files, labels

def train_model():
    print("Loading file paths...")
    files, labels = load_data_paths()
    
    if not files:
        print("No data found! Please run data_loader.py first.")
        return

    print(f"Found {len(files)} files.")
    
    # Train/Val split
    train_files, val_files, train_labels, val_labels = train_test_split(files, labels, test_size=0.2, random_state=42)
    
    train_dataset = VoiceDataset(train_files, train_labels)
    val_dataset = VoiceDataset(val_files, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = VoiceDetectorCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    epochs = 10 # Increased epochs for better learning of hard negatives
    
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            targets = targets.unsqueeze(1) # Match output shape (Batch, 1)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")
        
        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                targets = targets.unsqueeze(1)
                outputs = model(inputs)
                
                predicted = (outputs > 0.5).float()
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        print(f"Validation Accuracy: {100 * correct / total:.2f}%")

    # Save model
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
