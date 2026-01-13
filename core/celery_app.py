"""Celery application configuration."""
from celery import Celery
from app.config import settings

# Use REDIS_URL for both broker and backend if CELERY_* not set
broker_url = settings.CELERY_BROKER_URL or settings.REDIS_URL
backend_url = settings.CELERY_RESULT_BACKEND or settings.REDIS_URL

celery_app = Celery(
    "truthlens",
    broker=broker_url,
    backend=backend_url,
    include=[
        "ingestion.tasks",
        "layers.metadata.tasks",
        "layers.neural.tasks",
        "layers.behavioral.tasks",
        "ensemble.tasks",
        "storage.cleanup",
    ]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=300,  # 5 minutes max per task
    task_soft_time_limit=240,  # 4 minutes soft limit
    worker_prefetch_multiplier=1,  # Fair task distribution
    worker_max_tasks_per_child=50,  # Prevent memory leaks
    task_routes={
        "ingestion.tasks.*": {"queue": "ingestion"},
        "layers.metadata.tasks.*": {"queue": "metadata"},
        "layers.neural.tasks.*": {"queue": "neural"},
        "layers.behavioral.tasks.*": {"queue": "behavioral"},
        "ensemble.tasks.*": {"queue": "ensemble"},
        "storage.cleanup.*": {"queue": "cleanup"},
    },
    beat_schedule={
        "cleanup-old-files": {
            "task": "storage.cleanup.cleanup_old_files",
            "schedule": 3600.0,  # Run every hour
        },
    },
)

