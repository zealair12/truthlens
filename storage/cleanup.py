"""Cleanup tasks for old files and Redis keys."""
from celery import Task
from core.celery_app import celery_app
from core.utils import redis_client
from core.constants import (
    REDIS_KEY_VIDEO,
    REDIS_KEY_LAYER,
    REDIS_KEY_RESULT,
    REDIS_KEY_ERROR,
    TTL_VIDEO,
    TTL_LAYER,
    TTL_RESULT,
)
from app.config import settings
from pathlib import Path
import time
import json


@celery_app.task(name="storage.cleanup.cleanup_old_files")
def cleanup_old_files():
    """
    Periodic task to delete old video files and Redis keys.
    Runs every hour via Celery beat.
    """
    redis = redis_client()
    deleted_files = 0
    deleted_keys = 0
    
    # Clean up old video files (>1 hour)
    current_time = time.time()
    for video_file in settings.TMP_DIR.glob("video_*.mp4"):
        try:
            file_age = current_time - video_file.stat().st_mtime
            if file_age > TTL_VIDEO:
                video_file.unlink()
                deleted_files += 1
        except Exception as e:
            print(f"Warning: Failed to delete {video_file}: {e}")
    
    # Clean up old frame directories
    for frame_dir in settings.TMP_DIR.glob("frames_*"):
        try:
            dir_age = current_time - frame_dir.stat().st_mtime
            if dir_age > TTL_VIDEO:
                import shutil
                shutil.rmtree(frame_dir)
                deleted_files += 1
        except Exception as e:
            print(f"Warning: Failed to delete {frame_dir}: {e}")
    
    # Clean up old Redis keys (they should auto-expire, but clean up manually)
    # Scan for old task keys
    try:
        for key in redis.scan_iter(match="video:*"):
            ttl = redis.ttl(key)
            if ttl == -1:  # No expiration set
                redis.delete(key)
                deleted_keys += 1
        
        for key in redis.scan_iter(match="layer:*"):
            ttl = redis.ttl(key)
            if ttl == -1:
                redis.delete(key)
                deleted_keys += 1
        
        for key in redis.scan_iter(match="error:*"):
            ttl = redis.ttl(key)
            if ttl == -1:
                redis.delete(key)
                deleted_keys += 1
    except Exception as e:
        print(f"Warning: Failed to clean Redis keys: {e}")
    
    return {
        "status": "success",
        "deleted_files": deleted_files,
        "deleted_keys": deleted_keys
    }

