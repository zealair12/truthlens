"""Constants used across the application."""
from typing import List

# Layer weights (base)
METADATA_WEIGHT = 0.15
NEURAL_WEIGHT = 0.50
BEHAVIORAL_WEIGHT = 0.35

# AI software keywords for metadata detection
AI_SOFTWARE_KEYWORDS: List[str] = [
    "runway", "synthesia", "heygen", "d-id", "stable diffusion",
    "midjourney", "dall-e", "deepfake", "face swap", "wombo",
    "reface", "deepfacelab", "faceswap"
]

# Normal frame rates (fps)
NORMAL_FPS: List[float] = [23.976, 24, 25, 29.97, 30, 59.94, 60]

# Blink rate thresholds (blinks per minute)
NORMAL_BLINK_RATE_MIN = 10
NORMAL_BLINK_RATE_MAX = 30

# Lip-sync correlation threshold
LIP_SYNC_THRESHOLD = 0.5

# Score thresholds for labels
SCORE_LIKELY_AUTHENTIC = 0.3
SCORE_UNCERTAIN = 0.6
SCORE_LIKELY_AI = 0.8

# Processing limits
MAX_VIDEO_DURATION_SECONDS = 30
FRAME_SAMPLING_FPS = 2.0
MAX_FILE_SIZE_MB = 100

# Redis key patterns
REDIS_KEY_VIDEO = "video:{task_id}"
REDIS_KEY_LAYER = "layer:{task_id}:{layer_name}"
REDIS_KEY_RESULT = "result:{task_id}"
REDIS_KEY_ERROR = "error:{task_id}"
REDIS_KEY_CACHE = "cache:{video_hash}"

# TTLs (in seconds)
TTL_VIDEO = 3600  # 1 hour
TTL_LAYER = 3600  # 1 hour
TTL_RESULT = 86400  # 24 hours
TTL_CACHE = 86400  # 24 hours

