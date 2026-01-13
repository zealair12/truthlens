"""Celery tasks for ensemble fusion."""
from celery import Task
from core.celery_app import celery_app
from core.utils import redis_client
from core.constants import REDIS_KEY_LAYER, REDIS_KEY_RESULT, TTL_RESULT
from ensemble.fuse import load_layers, fuse_layers
import time
import json


@celery_app.task(bind=True, name="ensemble_fuse")
def ensemble_fuse(self: Task, task_id: str):
    """
    Celery task: Wait for all layers and fuse results.
    """
    redis = redis_client()
    start_time = time.time()
    timeout = 300  # 5 minutes
    
    # Poll until all layers are ready
    while time.time() - start_time < timeout:
        try:
            metadata, neural, behavioral = load_layers(task_id)
            
            # All layers ready, fuse them
            processing_time = time.time() - start_time
            final_output = fuse_layers(
                metadata, 
                neural, 
                behavioral,
                task_id,
                processing_time
            )
            
            # Store result in Redis
            redis.set(
                REDIS_KEY_RESULT.format(task_id=task_id),
                final_output.model_dump_json(),
                ex=TTL_RESULT
            )
            
            return {
                "status": "success",
                "task_id": task_id,
                "overall_score": final_output.overall_score,
                "label": final_output.label
            }
            
        except ValueError:
            # Layers not ready yet, wait and retry
            time.sleep(2)
            continue
        except Exception as exc:
            from core.constants import REDIS_KEY_ERROR
            redis.set(
                f"{REDIS_KEY_ERROR.format(task_id=task_id)}:ensemble", 
                str(exc), 
                ex=TTL_RESULT
            )
            raise self.retry(exc=exc, countdown=30, max_retries=3)
    
    # Timeout
    raise TimeoutError(f"Ensemble fusion timed out for task {task_id}")

