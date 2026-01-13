"""Celery tasks for video ingestion."""
from celery import Task
from core.celery_app import celery_app
from core.utils import redis_client
from core.constants import REDIS_KEY_VIDEO, TTL_VIDEO
from ingestion.ingest import ingest_url, ingest_file
import json
from pathlib import Path
from typing import Optional


@celery_app.task(bind=True, name="ingest_video")
def ingest_video(
    self: Task, 
    task_id: str, 
    url: Optional[str] = None, 
    file_name: Optional[str] = None
):
    """
    Celery task: Download/save video, store in Redis, trigger layers.
    """
    redis = redis_client()
    
    try:
        # Ingest video
        if url:
            result = ingest_url(task_id, url)
        elif file_name:
            result = ingest_file(task_id, Path(file_name))
        else:
            raise ValueError("Either url or file_name must be provided")
        
        # Store in Redis
        redis.set(
            REDIS_KEY_VIDEO.format(task_id=task_id),
            json.dumps(result),
            ex=TTL_VIDEO
        )
        
        # Trigger all layer tasks in parallel
        from layers.metadata.tasks import metadata_layer
        from layers.neural.tasks import neural_layer
        from layers.behavioral.tasks import behavioral_layer
        from ensemble.tasks import ensemble_fuse
        
        metadata_layer.delay(task_id)
        neural_layer.delay(task_id)
        behavioral_layer.delay(task_id)
        ensemble_fuse.delay(task_id)  # Will wait for layers
        
        return {"status": "success", "task_id": task_id}
        
    except Exception as exc:
        # Store error in Redis
        from core.constants import REDIS_KEY_ERROR
        redis.set(REDIS_KEY_ERROR.format(task_id=task_id), str(exc), ex=TTL_VIDEO)
        raise self.retry(exc=exc, countdown=60, max_retries=3)

