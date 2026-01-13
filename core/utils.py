"""Shared utility functions."""
import subprocess
import json
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any
import redis
from app.config import settings
import cv2
import yt_dlp


def redis_client() -> redis.Redis:
    """Get configured Redis client."""
    return redis.from_url(
        settings.REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )


def ffmpeg_extract_frames(
    video_path: Path, 
    fps: float = 2.0, 
    output_dir: Optional[Path] = None
) -> List[Path]:
    """
    Extract frames at specified FPS using FFmpeg.
    Returns list of frame file paths.
    """
    if output_dir is None:
        output_dir = Path(settings.TMP_DIR) / f"frames_{video_path.stem}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_pattern = str(output_dir / "frame_%06d.jpg")
    
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-q:v", "2",  # High quality
        output_pattern,
        "-y"  # Overwrite
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        return sorted(output_dir.glob("frame_*.jpg"))
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"FFmpeg frame extraction timed out for {video_path}")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"FFmpeg frame extraction failed: {e.stderr.decode()}")


def run_yt_dlp(url: str, output_path: Path, max_duration: int = 30) -> Dict[str, Any]:
    """
    Download video from URL using yt-dlp.
    Limits to first max_duration seconds.
    Returns info dict with metadata.
    """
    ydl_opts = {
        "format": "best[ext=mp4]/best",
        "outtmpl": str(output_path),
        "quiet": True,
        "no_warnings": True,
        "extract_flat": False,
        "noplaylist": True,
    }
    
    # Limit duration
    if max_duration:
        ydl_opts["postprocessors"] = [{
            "key": "FFmpegVideoRemuxer",
            "preferedformat": "mp4",
        }]
        ydl_opts["postprocessor_args"] = {
            "ffmpeg": ["-t", str(max_duration)]
        }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            return info
    except Exception as e:
        raise RuntimeError(f"yt-dlp download failed: {str(e)}")


def compute_video_hash(video_path: Path) -> str:
    """Compute SHA256 hash of video file."""
    sha256_hash = hashlib.sha256()
    with open(video_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def validate_video_file(file_path: Path) -> bool:
    """Validate that file is a video file."""
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v"}
    return file_path.suffix.lower() in video_extensions


def get_file_size_mb(file_path: Path) -> float:
    """Get file size in MB."""
    return file_path.stat().st_size / (1024 * 1024)

