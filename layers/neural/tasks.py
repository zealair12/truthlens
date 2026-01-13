"""Celery tasks for neural layer."""
from celery import Task
from core.celery_app import celery_app
from core.utils import redis_client
from core.constants import REDIS_KEY_VIDEO, REDIS_KEY_LAYER, TTL_LAYER
from core.schemas import NeuralLayer
import json
from pathlib import Path


def _safe_neural_analysis(video_path: Path, device: str):
    """
    Run neural analysis with comprehensive error handling.
    Returns (visual_score, audio_score, face_detected, audio_detected, frame_count, details)
    """
    from layers.neural.preprocess import sample_frames, extract_faces, extract_audio_features
    
    visual_score = 0.0
    audio_score = None
    face_detected = False
    audio_detected = False
    frame_count = 0
    details = {"device": device, "errors": []}
    
    # Sample frames
    try:
        frames = sample_frames(video_path, fps=2.0)
        frame_count = len(frames)
        details["frames_sampled"] = frame_count
    except Exception as e:
        details["errors"].append(f"Frame sampling failed: {str(e)[:100]}")
        frames = []
    
    # Extract faces
    face_images = []
    if frames:
        try:
            face_images = extract_faces(frames)
            face_detected = len(face_images) > 0 and any(
                img is not None and img.size > 0 for img in face_images
            )
            details["faces_detected"] = len(face_images) if face_detected else 0
        except Exception as e:
            details["errors"].append(f"Face extraction failed: {str(e)[:100]}")
    
    # Visual model inference (skip if no faces or likely to crash)
    if face_detected:
        try:
            # Use CPU to avoid MPS crashes
            from layers.neural.models import load_visual_model, predict_visual
            visual_model = load_visual_model("cpu")  # Force CPU for stability
            visual_score = predict_visual(visual_model, face_images, "cpu")
            details["visual_inference"] = "success"
        except Exception as e:
            details["errors"].append(f"Visual inference failed: {str(e)[:100]}")
            visual_score = 0.0
    
    # Audio analysis
    try:
        mel_spec = extract_audio_features(video_path)
        audio_detected = mel_spec is not None
        
        if audio_detected:
            try:
                from layers.neural.models import load_audio_model, predict_audio
                audio_model = load_audio_model("cpu")  # Force CPU for stability
                audio_score = predict_audio(audio_model, mel_spec, "cpu")
                details["audio_inference"] = "success"
            except Exception as e:
                details["errors"].append(f"Audio inference failed: {str(e)[:100]}")
                audio_score = None
                audio_detected = False
    except Exception as e:
        details["errors"].append(f"Audio extraction failed: {str(e)[:100]}")
    
    return visual_score, audio_score, face_detected, audio_detected, frame_count, details


@celery_app.task(bind=True, name="neural_layer", soft_time_limit=120, time_limit=180)
def neural_layer(self: Task, task_id: str):
    """
    Celery task: Run neural network analysis on video.
    Uses CPU to avoid MPS crashes on Apple Silicon.
    """
    redis = redis_client()
    
    try:
        # Get video path from Redis
        video_data_json = redis.get(REDIS_KEY_VIDEO.format(task_id=task_id))
        if not video_data_json:
            raise ValueError(f"Video data not found for task {task_id}")
        
        video_data = json.loads(video_data_json)
        video_path = Path(video_data["local_path"])
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Use CPU to avoid crashes - MPS has stability issues
        device = "cpu"
        
        # Run analysis with error handling
        visual_score, audio_score, face_detected, audio_detected, frame_count, details = \
            _safe_neural_analysis(video_path, device)
        
        # Fusion score: 60% visual, 40% audio (if audio exists)
        if audio_score is not None:
            fusion_score = 0.6 * visual_score + 0.4 * audio_score
        else:
            fusion_score = visual_score
        
        # Create NeuralLayer
        layer = NeuralLayer(
            visual_score=visual_score,
            audio_score=audio_score,
            fusion_score=fusion_score,
            face_detected=face_detected,
            frame_count=frame_count,
            audio_detected=audio_detected,
            details=details
        )
        
        # Store in Redis
        redis.set(
            REDIS_KEY_LAYER.format(task_id=task_id, layer_name="neural"),
            layer.model_dump_json(),
            ex=TTL_LAYER
        )
        
        return {"status": "success", "task_id": task_id, "fusion_score": fusion_score}
        
    except Exception as exc:
        # Store fallback result so ensemble can complete
        fallback_layer = NeuralLayer(
            visual_score=0.0,
            audio_score=None,
            fusion_score=0.0,
            face_detected=False,
            frame_count=0,
            audio_detected=False,
            details={"error": str(exc)[:200], "fallback": True}
        )
        
        redis.set(
            REDIS_KEY_LAYER.format(task_id=task_id, layer_name="neural"),
            fallback_layer.model_dump_json(),
            ex=TTL_LAYER
        )
        
        # Also store error for debugging
        from core.constants import REDIS_KEY_ERROR
        redis.set(
            f"{REDIS_KEY_ERROR.format(task_id=task_id)}:neural", 
            str(exc)[:500], 
            ex=TTL_LAYER
        )
        
        # Don't retry - return fallback result
        return {"status": "fallback", "task_id": task_id, "error": str(exc)[:100]}

