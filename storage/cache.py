"""Caching utilities for video analysis results."""
from core.utils import redis_client, compute_video_hash
from core.constants import REDIS_KEY_CACHE, TTL_CACHE
from core.schemas import FinalOutput
from pathlib import Path
import json
from typing import Optional


def get_cached_result(video_path: Path) -> Optional[FinalOutput]:
    """
    Check if video has been analyzed before.
    Returns cached FinalOutput if found, None otherwise.
    """
    try:
        video_hash = compute_video_hash(video_path)
        cache_key = REDIS_KEY_CACHE.format(video_hash=video_hash)
        
        redis = redis_client()
        cached_json = redis.get(cache_key)
        
        if cached_json:
            return FinalOutput.model_validate_json(cached_json)
        
        return None
    except Exception as e:
        print(f"Warning: Cache lookup failed: {e}")
        return None


def cache_result(video_path: Path, result: FinalOutput):
    """
    Cache analysis result by video hash.
    """
    try:
        video_hash = compute_video_hash(video_path)
        cache_key = REDIS_KEY_CACHE.format(video_hash=video_hash)
        
        redis = redis_client()
        redis.set(
            cache_key,
            result.model_dump_json(),
            ex=TTL_CACHE
        )
    except Exception as e:
        print(f"Warning: Cache write failed: {e}")

