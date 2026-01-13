"""Preprocessing for neural network analysis."""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional
import subprocess
import librosa
from core.utils import ffmpeg_extract_frames

# Model paths
MODELS_DIR = Path(__file__).parent.parent.parent / "models"
FACE_DETECTOR_MODEL = MODELS_DIR / "face_detector.tflite"

# Try new MediaPipe API first, fallback to old API
try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    import mediapipe as mp
    MEDIAPIPE_NEW_API = True
except ImportError:
    try:
        import mediapipe as mp
        mp_face_detection = mp.solutions.face_detection
        MEDIAPIPE_NEW_API = False
    except ImportError:
        raise ImportError("MediaPipe is not installed. Run: pip install mediapipe")


def sample_frames(video_path: Path, fps: float = 2.0) -> List[np.ndarray]:
    """
    Sample frames from video at specified FPS.
    Returns list of BGR images (numpy arrays).
    """
    frame_files = ffmpeg_extract_frames(video_path, fps=fps)
    frames = []
    for f in frame_files:
        img = cv2.imread(str(f))
        if img is not None:
            frames.append(img)
    return frames


def extract_faces(frames: List[np.ndarray]) -> List[np.ndarray]:
    """
    Extract face crops from frames using MediaPipe.
    Returns list of normalized face images (224x224).
    """
    face_crops = []
    
    if MEDIAPIPE_NEW_API:
        # New MediaPipe Tasks API
        if not FACE_DETECTOR_MODEL.exists():
            print(f"Warning: Face detector model not found at {FACE_DETECTOR_MODEL}, using center crops")
            # Return center crops for all frames
            for frame in frames:
                h, w = frame.shape[:2]
                center_crop = frame[h//4:3*h//4, w//4:3*w//4]
                face_resized = cv2.resize(center_crop, (224, 224))
                face_crops.append(face_resized)
            return face_crops
        
        base_options = python.BaseOptions(model_asset_path=str(FACE_DETECTOR_MODEL))
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=0.5
        )
        detector = vision.FaceDetector.create_from_options(options)
        
        for frame in frames:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            detection_result = detector.detect(mp_image)
            
            if detection_result.detections:
                # Take first face
                detection = detection_result.detections[0]
                bbox = detection.bounding_box
                
                h, w = frame.shape[:2]
                x = bbox.origin_x
                y = bbox.origin_y
                width = bbox.width
                height = bbox.height
                
                # Expand crop slightly
                x = max(0, x - width // 10)
                y = max(0, y - height // 10)
                width = min(w - x, int(width * 1.2))
                height = min(h - y, int(height * 1.2))
                
                face_crop = frame[y:y+height, x:x+width]
                if face_crop.size > 0:
                    face_resized = cv2.resize(face_crop, (224, 224))
                    face_crops.append(face_resized)
                else:
                    # Fallback to center crop
                    h, w = frame.shape[:2]
                    center_crop = frame[h//4:3*h//4, w//4:3*w//4]
                    face_resized = cv2.resize(center_crop, (224, 224))
                    face_crops.append(face_resized)
            else:
                # No face detected, use center crop
                h, w = frame.shape[:2]
                center_crop = frame[h//4:3*h//4, w//4:3*w//4]
                face_resized = cv2.resize(center_crop, (224, 224))
                face_crops.append(face_resized)
        
        detector.close()
    else:
        # Old MediaPipe Solutions API
        face_detection = mp_face_detection.FaceDetection(
            model_selection=1,  # Full range model
            min_detection_confidence=0.5
        )
        
        for frame in frames:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_detection.process(rgb_frame)
            
            if results.detections:
                # Take first face
                detection = results.detections[0]
                bbox = detection.location_data.relative_bounding_box
                
                h, w = frame.shape[:2]
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Expand crop slightly
                x = max(0, x - width // 10)
                y = max(0, y - height // 10)
                width = min(w - x, int(width * 1.2))
                height = min(h - y, int(height * 1.2))
                
                face_crop = frame[y:y+height, x:x+width]
                if face_crop.size > 0:
                    face_resized = cv2.resize(face_crop, (224, 224))
                    face_crops.append(face_resized)
                else:
                    # Fallback to center crop
                    h, w = frame.shape[:2]
                    center_crop = frame[h//4:3*h//4, w//4:3*w//4]
                    face_resized = cv2.resize(center_crop, (224, 224))
                    face_crops.append(face_resized)
            else:
                # No face detected, use center crop
                h, w = frame.shape[:2]
                center_crop = frame[h//4:3*h//4, w//4:3*w//4]
                face_resized = cv2.resize(center_crop, (224, 224))
                face_crops.append(face_resized)
        
        face_detection.close()
    
    return face_crops


def extract_audio_features(video_path: Path) -> Optional[np.ndarray]:
    """
    Extract audio from video and compute mel-spectrogram.
    Returns mel-spectrogram array or None if no audio.
    """
    # Extract audio with FFmpeg
    audio_path = video_path.parent / f"{video_path.stem}_audio.wav"
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000",  # 16kHz sample rate
        "-ac", "1",  # Mono
        str(audio_path),
        "-y"
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    
    # Load audio and compute mel-spectrogram
    try:
        if not audio_path.exists():
            return None
            
        y, sr = librosa.load(str(audio_path), sr=16000)
        if len(y) == 0:
            return None
        
        # Compute mel-spectrogram
        mel = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=80, n_fft=2048, hop_length=512
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # Normalize to [0, 1]
        mel_db = (mel_db + 80) / 80
        mel_db = np.clip(mel_db, 0, 1)
        
        return mel_db
        
    except Exception:
        return None
    finally:
        # Cleanup
        if audio_path.exists():
            try:
                audio_path.unlink()
            except:
                pass

