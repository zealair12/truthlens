"""Celery tasks for metadata layer."""
from celery import Task
from core.celery_app import celery_app
from core.utils import redis_client
from core.constants import REDIS_KEY_VIDEO, REDIS_KEY_LAYER, TTL_LAYER
from core.schemas import MetadataLayer
from layers.metadata.analyzer import analyze_metadata
import json
from pathlib import Path


@celery_app.task(bind=True, name="metadata_layer")
def metadata_layer(self: Task, task_id: str):
    """
    Celery task: Run metadata analysis on video.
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
        
        # Run metadata analysis
        layer_result = analyze_metadata(video_path)
        
        # Store in Redis
        redis.set(
            REDIS_KEY_LAYER.format(task_id=task_id, layer_name="metadata"),
            layer_result.model_dump_json(),
            ex=TTL_LAYER
        )
        
        return {"status": "success", "task_id": task_id, "score": layer_result.score}
        
    except Exception as exc:
        from core.constants import REDIS_KEY_ERROR
        redis.set(
            f"{REDIS_KEY_ERROR.format(task_id=task_id)}:metadata", 
            str(exc), 
            ex=TTL_LAYER
        )
        raise self.retry(exc=exc, countdown=30, max_retries=3)

