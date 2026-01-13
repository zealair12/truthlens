"""Fusion logic for combining layer results."""
from core.schemas import MetadataLayer, NeuralLayer, BehavioralLayer, FinalOutput
from core.utils import redis_client
from core.constants import (
    METADATA_WEIGHT,
    NEURAL_WEIGHT,
    BEHAVIORAL_WEIGHT,
    REDIS_KEY_LAYER,
    SCORE_LIKELY_AUTHENTIC,
    SCORE_UNCERTAIN,
    SCORE_LIKELY_AI,
)
import json
from typing import Dict, Tuple


def load_layers(task_id: str) -> Tuple[MetadataLayer, NeuralLayer, BehavioralLayer]:
    """
    Load all three layer results from Redis.
    Returns (metadata, neural, behavioral) or raises if missing.
    """
    redis = redis_client()
    
    meta_json = redis.get(REDIS_KEY_LAYER.format(task_id=task_id, layer_name="metadata"))
    neural_json = redis.get(REDIS_KEY_LAYER.format(task_id=task_id, layer_name="neural"))
    behav_json = redis.get(REDIS_KEY_LAYER.format(task_id=task_id, layer_name="behavioral"))
    
    if not meta_json:
        raise ValueError(f"Missing metadata layer result for task {task_id}")
    if not neural_json:
        raise ValueError(f"Missing neural layer result for task {task_id}")
    if not behav_json:
        raise ValueError(f"Missing behavioral layer result for task {task_id}")
    
    metadata = MetadataLayer.model_validate_json(meta_json)
    neural = NeuralLayer.model_validate_json(neural_json)
    behavioral = BehavioralLayer.model_validate_json(behav_json)
    
    return metadata, neural, behavioral


def compute_weights(
    metadata: MetadataLayer, 
    neural: NeuralLayer, 
    behavioral: BehavioralLayer
) -> Dict[str, float]:
    """
    Compute dynamic weights based on reliability flags.
    Returns {"metadata": w1, "neural": w2, "behavioral": w3}
    """
    # Base weights
    w_meta = METADATA_WEIGHT
    w_neural = NEURAL_WEIGHT
    w_behav = BEHAVIORAL_WEIGHT
    
    # Adjust if no audio
    if not neural.audio_detected:
        # Redistribute audio weight to visual
        w_neural = 0.60  # Visual gets more weight
        w_behav = 0.25   # Behavioral gets less
    
    # Adjust if no face
    if not neural.face_detected:
        w_behav = 0.10   # Behavioral needs faces
        w_neural = 0.40  # Neural still works on frames
        w_meta = 0.50    # Metadata becomes more important
    
    # Normalize
    total = w_meta + w_neural + w_behav
    if total == 0:
        # Fallback to equal weights
        return {
            "metadata": 1/3,
            "neural": 1/3,
            "behavioral": 1/3
        }
    
    return {
        "metadata": w_meta / total,
        "neural": w_neural / total,
        "behavioral": w_behav / total
    }


def fuse_layers(
    metadata: MetadataLayer, 
    neural: NeuralLayer, 
    behavioral: BehavioralLayer,
    task_id: str,
    processing_time: float = 0.0
) -> FinalOutput:
    """
    Combine layers into final output with explanations.
    """
    weights = compute_weights(metadata, neural, behavioral)
    
    # Compute overall score
    overall_score = (
        weights["metadata"] * metadata.score +
        weights["neural"] * neural.fusion_score +
        weights["behavioral"] * behavioral.score
    )
    
    # Ensure score is in valid range
    overall_score = max(0.0, min(1.0, overall_score))
    
    # Determine label
    if overall_score < SCORE_LIKELY_AUTHENTIC:
        label = "Likely Authentic"
    elif overall_score < SCORE_UNCERTAIN:
        label = "Uncertain"
    elif overall_score < SCORE_LIKELY_AI:
        label = "Likely AI-Generated"
    else:
        label = "High Confidence AI"
    
    # Build conditions list
    conditions = []
    if not neural.audio_detected:
        conditions.append("no_audio")
    if not neural.face_detected:
        conditions.append("no_face_detected")
    if neural.frame_count < 60:  # Less than 30 seconds at 2fps
        conditions.append("short_clip_30s")
    
    # Build explanations
    explanations = []
    
    if metadata.flags:
        explanations.append(f"Metadata analysis detected: {', '.join(metadata.flags)}")
    
    if neural.fusion_score > 0.6:
        explanations.append("Neural network analysis indicates strong AI generation patterns.")
    elif neural.fusion_score > 0.4:
        explanations.append("Neural network analysis detected some AI generation indicators.")
    
    if behavioral.flags:
        explanations.append(f"Behavioral analysis found: {', '.join(behavioral.flags)}")
    
    if not explanations:
        explanations.append("No significant AI generation indicators detected.")
    
    return FinalOutput(
        overall_score=overall_score,
        label=label,
        layer_scores={
            "metadata": metadata.score,
            "neural_visual": neural.visual_score,
            "neural_audio": neural.audio_score if neural.audio_score is not None else 0.0,
            "neural_fusion": neural.fusion_score,
            "behavioral": behavioral.score
        },
        conditions=conditions,
        explanations=explanations,
        task_id=task_id,
        processing_time_seconds=processing_time
    )

