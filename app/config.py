"""Application configuration."""
from pydantic_settings import BaseSettings
from typing import Optional
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Redis configuration
    REDIS_URL: str = "redis://localhost:6379/0"
    
    # Temporary directory for video storage
    TMP_DIR: Path = Path("/tmp/truthlens")
    
    # yt-dlp configuration
    YTDLP_PATH: Optional[str] = None
    
    # Model paths
    MODELS_DIR: Path = Path("models")
    
    # Processing limits
    MAX_VIDEO_DURATION: int = 30
    MAX_FILE_SIZE_MB: int = 100
    
    # Celery configuration
    CELERY_BROKER_URL: Optional[str] = None
    CELERY_RESULT_BACKEND: Optional[str] = None
    
    # API configuration
    API_HOST: str = "127.0.0.1"  # Only local access by default (secure)
    API_PORT: int = 8000
    API_RELOAD: bool = False
    
    # CORS - Restrict to specific origins in production
    # Set CORS_ORIGINS env var to comma-separated list for production
    CORS_ORIGINS: list = ["http://localhost:8000", "http://127.0.0.1:8000"]
    
    # Rate limiting (applies to /analyze/* endpoints only)
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 30  # Increased for better UX
    RATE_LIMIT_WINDOW: int = 60  # seconds
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()

# Ensure tmp directory exists
settings.TMP_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)

