"""Behavioral analysis for deepfake detection."""
import cv2
import numpy as np
from pathlib import Path
from scipy import signal
from scipy.spatial import ConvexHull
import librosa
from core.schemas import BehavioralLayer
from core.constants import (
    NORMAL_BLINK_RATE_MIN, 
    NORMAL_BLINK_RATE_MAX, 
    LIP_SYNC_THRESHOLD
)

# Model paths
MODELS_DIR = Path(__file__).parent.parent.parent / "models"
FACE_LANDMARKER_MODEL = MODELS_DIR / "face_landmarker.task"

# Try new MediaPipe API first, fallback to old API
try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    import mediapipe as mp
    MEDIAPIPE_NEW_API = True
    # Try to use old API if available (for face_mesh)
    try:
        mp_face_mesh = mp.solutions.face_mesh
        HAS_OLD_FACE_MESH = True
    except AttributeError:
        HAS_OLD_FACE_MESH = False
except ImportError:
    try:
        import mediapipe as mp
        mp_face_mesh = mp.solutions.face_mesh
        MEDIAPIPE_NEW_API = False
        HAS_OLD_FACE_MESH = True
    except (ImportError, AttributeError):
        raise ImportError("MediaPipe is not installed. Run: pip install mediapipe")

# Eye landmark indices (MediaPipe)
LEFT_EYE_INDICES = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318]


def eye_aspect_ratio(landmarks, eye_indices):
    """Calculate EAR (Eye Aspect Ratio)."""
    points = np.array([(landmarks.landmark[i].x, landmarks.landmark[i].y) 
                      for i in eye_indices])
    # Vertical distances
    v1 = np.linalg.norm(points[1] - points[5])
    v2 = np.linalg.norm(points[2] - points[4])
    # Horizontal distance
    h = np.linalg.norm(points[0] - points[3])
    if h == 0:
        return 0.5  # Default if division by zero
    ear = (v1 + v2) / (2.0 * h)
    return ear


def calculate_blink_rate(video_path: Path) -> float:
    """
    Calculate blink rate (blinks per minute) using eye aspect ratio.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    
    # Use old API if available (it has face_mesh)
    if HAS_OLD_FACE_MESH:
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        blinks = 0
        frame_count = 0
        ear_threshold = 0.25
        ear_consecutive_frames = 0
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE_INDICES)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE_INDICES)
                avg_ear = (left_ear + right_ear) / 2.0
                
                if avg_ear < ear_threshold:
                    ear_consecutive_frames += 1
                else:
                    if ear_consecutive_frames >= 2:  # Blink detected
                        blinks += 1
                    ear_consecutive_frames = 0
        
        cap.release()
        face_mesh.close()
        
        # Calculate blinks per minute
        duration_minutes = frame_count / (fps * 60) if fps > 0 else frame_count / 1800
        blink_rate = blinks / duration_minutes if duration_minutes > 0 else 0
        
        return blink_rate
    else:
        # New API - use FaceLandmarker task
        try:
            if not FACE_LANDMARKER_MODEL.exists():
                print(f"Warning: Face landmarker model not found at {FACE_LANDMARKER_MODEL}")
                cap.release()
                return 15.0  # Default average blink rate
            
            base_options = python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_MODEL))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            face_landmarker = vision.FaceLandmarker.create_from_options(options)
            
            blinks = 0
            frame_count = 0
            ear_threshold = 0.25
            ear_consecutive_frames = 0
            
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            frame_timestamp_ms = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                detection_result = face_landmarker.detect_for_video(mp_image, frame_timestamp_ms)
                frame_timestamp_ms += int(1000 / fps) if fps > 0 else 33
                
                if detection_result.face_landmarks:
                    # Get first face landmarks
                    landmarks = detection_result.face_landmarks[0]
                    
                    # Convert to format compatible with eye_aspect_ratio
                    class LandmarkWrapper:
                        def __init__(self, landmarks):
                            self.landmark = [type('Landmark', (), {'x': l.x, 'y': l.y, 'z': l.z})() 
                                           for l in landmarks]
                    
                    wrapped_landmarks = LandmarkWrapper(landmarks)
                    left_ear = eye_aspect_ratio(wrapped_landmarks, LEFT_EYE_INDICES)
                    right_ear = eye_aspect_ratio(wrapped_landmarks, RIGHT_EYE_INDICES)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    if avg_ear < ear_threshold:
                        ear_consecutive_frames += 1
                    else:
                        if ear_consecutive_frames >= 2:  # Blink detected
                            blinks += 1
                        ear_consecutive_frames = 0
            
            cap.release()
            face_landmarker.close()
            
            # Calculate blinks per minute
            duration_minutes = frame_count / (fps * 60) if fps > 0 else frame_count / 1800
            blink_rate = blinks / duration_minutes if duration_minutes > 0 else 0
            
            return blink_rate
        except Exception as e:
            print(f"Warning: Face landmarker failed, using default: {e}")
            cap.release()
            return 15.0  # Default average blink rate


def calculate_lip_sync_correlation(video_path: Path) -> float:
    """
    Calculate correlation between lip movement and audio energy.
    Returns correlation coefficient (0-1).
    """
    try:
        # Extract audio
        audio, sr = librosa.load(str(video_path), sr=16000)
        if len(audio) == 0:
            return 0.0
        
        audio_energy = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
        
        # Extract lip area per frame
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 0.0
        
        # Use old API if available
        if HAS_OLD_FACE_MESH:
            face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
        else:
            # New API - use FaceLandmarker
            try:
                base_options = python.BaseOptions(model_asset_path=None)
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5
                )
                face_landmarker = vision.FaceLandmarker.create_from_options(options)
            except Exception as e:
                print(f"Warning: Face landmarker initialization failed: {e}")
                cap.release()
                return 0.5
        
        lip_areas = []
        frame_count = 0
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_timestamp_ms = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            if HAS_OLD_FACE_MESH:
                results = face_mesh.process(rgb_frame)
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0]
                    lip_points = np.array([(landmarks.landmark[i].x, landmarks.landmark[i].y) 
                                          for i in LIP_INDICES])
                    try:
                        # Calculate lip area (convex hull)
                        hull = ConvexHull(lip_points)
                        area = hull.volume  # Actually area in 2D
                        lip_areas.append(area)
                    except:
                        lip_areas.append(0)
                else:
                    lip_areas.append(0)
            else:
                # New API
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                detection_result = face_landmarker.detect_for_video(mp_image, frame_timestamp_ms)
                frame_timestamp_ms += int(1000 / fps) if fps > 0 else 33
                
                if detection_result.face_landmarks:
                    landmarks = detection_result.face_landmarks[0]
                    lip_points = np.array([(landmarks[i].x, landmarks[i].y) 
                                          for i in LIP_INDICES if i < len(landmarks)])
                    try:
                        if len(lip_points) > 0:
                            hull = ConvexHull(lip_points)
                            area = hull.volume
                            lip_areas.append(area)
                        else:
                            lip_areas.append(0)
                    except:
                        lip_areas.append(0)
                else:
                    lip_areas.append(0)
            
            frame_count += 1
        
        cap.release()
        if HAS_OLD_FACE_MESH:
            face_mesh.close()
        else:
            face_landmarker.close()
        
        # Resample to match audio frames
        if len(lip_areas) > 0 and len(audio_energy) > 0:
            lip_resampled = signal.resample(lip_areas, len(audio_energy))
            correlation = np.corrcoef(lip_resampled, audio_energy)[0, 1]
            if np.isnan(correlation):
                return 0.0
            return max(0.0, min(1.0, abs(correlation)))  # Normalize to [0, 1]
        
        return 0.0
    except Exception as e:
        print(f"Warning: Lip-sync calculation failed: {e}")
        return 0.0


def analyze_behavior(video_path: Path) -> BehavioralLayer:
    """
    Run all behavioral analyses and compute score.
    """
    blink_rate = calculate_blink_rate(video_path)
    lip_sync_corr = calculate_lip_sync_correlation(video_path)
    
    flags = []
    
    # Normal blink rate: 15-20 per minute
    if blink_rate < NORMAL_BLINK_RATE_MIN:
        flags.append("low_blink_rate")
    elif blink_rate > NORMAL_BLINK_RATE_MAX:
        flags.append("high_blink_rate")
    
    # Lip-sync threshold: correlation < 0.5 is suspicious
    if lip_sync_corr < LIP_SYNC_THRESHOLD and lip_sync_corr > 0:
        flags.append("lip_sync_mismatch")
    
    # Compute score: each flag adds 0.3, lip-sync mismatch adds 0.4
    score = 0.0
    if "low_blink_rate" in flags or "high_blink_rate" in flags:
        score += 0.3
    if "lip_sync_mismatch" in flags:
        score += 0.4
    
    score = min(score, 1.0)
    
    return BehavioralLayer(
        blink_rate=blink_rate,
        lip_sync_corr=lip_sync_corr if lip_sync_corr > 0 else None,
        score=score,
        flags=flags,
        details={
            "normal_blink_range": (NORMAL_BLINK_RATE_MIN, NORMAL_BLINK_RATE_MAX),
            "lip_sync_threshold": LIP_SYNC_THRESHOLD
        }
    )

