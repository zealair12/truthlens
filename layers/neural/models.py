"""Neural network models for deepfake detection."""
import torch
import torch.nn as nn
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from app.config import settings


class MesoNet(nn.Module):
    """MesoNet architecture for deepfake detection."""
    def __init__(self):
        super().__init__()
        # Simplified MesoNet (4 conv layers + 2 FC)
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.conv3 = nn.Conv2d(8, 16, 3, padding=1)
        self.conv4 = nn.Conv2d(16, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(16 * 28 * 28, 16)
        self.fc2 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.relu(self.conv3(x))
        x = self.pool(self.relu(self.conv4(x)))
        x = x.view(-1, 16 * 28 * 28)
        x = self.dropout(self.relu(self.fc1(x)))
        x = torch.sigmoid(self.fc2(x))
        return x


class AudioDeepfakeModel(nn.Module):
    """Simple CNN for audio deepfake detection."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Adjust input size based on mel-spectrogram dimensions
        self.fc1 = nn.Linear(64 * 20 * 50, 128)
        self.fc2 = nn.Linear(128, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        # Flatten based on actual size
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        # Adjust FC1 input size dynamically
        if x.size(1) != 64 * 20 * 50:
            # Use adaptive pooling or adjust FC layer
            x = nn.functional.adaptive_avg_pool2d(x.view(batch_size, 64, -1), (20, 50))
            x = x.view(batch_size, -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = torch.sigmoid(self.fc2(x))
        return x


# Global model cache
_visual_model_cache = None
_audio_model_cache = None


def load_visual_model(device: str = "mps") -> nn.Module:
    """
    Load MesoNet model weights.
    Uses cached model if available.
    """
    global _visual_model_cache
    
    if _visual_model_cache is not None:
        return _visual_model_cache
    
    model = MesoNet()
    
    # Try to load weights (if available)
    weights_path = settings.MODELS_DIR / "mesonet_weights.pth"
    if weights_path.exists():
        try:
            model.load_state_dict(torch.load(weights_path, map_location=device))
        except Exception as e:
            print(f"Warning: Could not load MesoNet weights: {e}")
    else:
        print("Warning: Using untrained MesoNet weights. Place trained weights in models/mesonet_weights.pth")
    
    model.to(device)
    model.eval()
    _visual_model_cache = model
    return model


def load_audio_model(device: str = "mps") -> nn.Module:
    """Load audio deepfake detection model."""
    global _audio_model_cache
    
    if _audio_model_cache is not None:
        return _audio_model_cache
    
    model = AudioDeepfakeModel()
    
    # Load weights if available
    weights_path = settings.MODELS_DIR / "audio_model.pth"
    if weights_path.exists():
        try:
            model.load_state_dict(torch.load(weights_path, map_location=device))
        except Exception as e:
            print(f"Warning: Could not load audio model weights: {e}")
    else:
        print("Warning: Using untrained audio model weights. Place trained weights in models/audio_model.pth")
    
    model.to(device)
    model.eval()
    _audio_model_cache = model
    return model


def predict_visual(model: nn.Module, face_images: List[np.ndarray], device: str = "mps") -> float:
    """
    Run visual model on face images.
    Returns average deepfake probability (0-1).
    """
    if not face_images:
        return 0.0
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    scores = []
    with torch.no_grad():
        for img in face_images:
            try:
                img_tensor = transform(img).unsqueeze(0).to(device)
                output = model(img_tensor)
                scores.append(output.item())
            except Exception as e:
                print(f"Warning: Failed to process frame: {e}")
                continue
    
    return float(np.mean(scores)) if scores else 0.0


def predict_audio(model: nn.Module, mel_spectrogram: np.ndarray, device: str = "mps") -> float:
    """
    Run audio model on mel-spectrogram.
    Returns deepfake probability (0-1).
    """
    try:
        # Reshape to (1, 1, n_mels, time)
        # Handle variable time dimensions
        mel_tensor = torch.FloatTensor(mel_spectrogram).unsqueeze(0).unsqueeze(0).to(device)
        
        # Pad or crop to expected size if needed
        expected_time = 50
        if mel_tensor.size(-1) < expected_time:
            mel_tensor = nn.functional.pad(mel_tensor, (0, expected_time - mel_tensor.size(-1)))
        elif mel_tensor.size(-1) > expected_time:
            mel_tensor = mel_tensor[..., :expected_time]
        
        with torch.no_grad():
            output = model(mel_tensor)
            return float(output.item())
    except Exception as e:
        print(f"Warning: Audio prediction failed: {e}")
        return 0.0

