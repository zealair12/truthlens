"""Video ingestion functions."""
from pathlib import Path
from typing import Dict, Any, Optional
import pymediainfo
import shutil
from app.config import settings
from core.utils import run_yt_dlp, validate_video_file, get_file_size_mb
from core.constants import MAX_FILE_SIZE_MB
from core.exceptions import VideoIngestionError


def ingest_url(task_id: str, url: str, tmp_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Download video from URL, save locally, extract basic info.
    Returns: {"local_path": str, "info": dict}
    """
    if tmp_dir is None:
        tmp_dir = settings.TMP_DIR
    
    output_path = tmp_dir / f"video_{task_id}.mp4"
    
    try:
        # Download with yt-dlp
        yt_info = run_yt_dlp(url, output_path, max_duration=settings.MAX_VIDEO_DURATION)
        
        # Extract metadata with pymediainfo
        media_info = pymediainfo.MediaInfo.parse(str(output_path))
        video_track = next((t for t in media_info.tracks if t.track_type == "Video"), None)
        audio_track = next((t for t in media_info.tracks if t.track_type == "Audio"), None)
        
        info = {
            "duration": float(video_track.duration) / 1000 if video_track and video_track.duration else 0,
            "fps": float(video_track.frame_rate) if video_track and video_track.frame_rate else 0,
            "width": int(video_track.width) if video_track and video_track.width else 0,
            "height": int(video_track.height) if video_track and video_track.height else 0,
            "codec": video_track.codec_id if video_track else None,
            "has_audio": audio_track is not None,
            "source_url": url,
            "file_size_mb": get_file_size_mb(output_path),
        }
        
        return {"local_path": str(output_path), "info": info}
        
    except Exception as e:
        # Cleanup on error
        if output_path.exists():
            output_path.unlink()
        raise VideoIngestionError(f"Failed to ingest URL {url}: {str(e)}")


def ingest_file(task_id: str, file_path: Path, tmp_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Move uploaded file to temp location, extract info.
    """
    if tmp_dir is None:
        tmp_dir = settings.TMP_DIR
    
    # Validate file
    if not file_path.exists():
        raise VideoIngestionError(f"File not found: {file_path}")
    
    if not validate_video_file(file_path):
        raise VideoIngestionError(f"Invalid video file: {file_path}")
    
    file_size_mb = get_file_size_mb(file_path)
    if file_size_mb > MAX_FILE_SIZE_MB:
        raise VideoIngestionError(f"File too large: {file_size_mb:.2f}MB > {MAX_FILE_SIZE_MB}MB")
    
    output_path = tmp_dir / f"video_{task_id}.mp4"
    
    try:
        # Copy file
        shutil.copy2(file_path, output_path)
        
        # Extract metadata
        media_info = pymediainfo.MediaInfo.parse(str(output_path))
        video_track = next((t for t in media_info.tracks if t.track_type == "Video"), None)
        audio_track = next((t for t in media_info.tracks if t.track_type == "Audio"), None)
        
        info = {
            "duration": float(video_track.duration) / 1000 if video_track and video_track.duration else 0,
            "fps": float(video_track.frame_rate) if video_track and video_track.frame_rate else 0,
            "width": int(video_track.width) if video_track and video_track.width else 0,
            "height": int(video_track.height) if video_track and video_track.height else 0,
            "codec": video_track.codec_id if video_track else None,
            "has_audio": audio_track is not None,
            "source_file": str(file_path),
            "file_size_mb": file_size_mb,
        }
        
        return {"local_path": str(output_path), "info": info}
        
    except Exception as e:
        # Cleanup on error
        if output_path.exists():
            output_path.unlink()
        raise VideoIngestionError(f"Failed to ingest file {file_path}: {str(e)}")

