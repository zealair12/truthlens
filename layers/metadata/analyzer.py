"""Metadata analysis for deepfake detection."""
import subprocess
import json
import pymediainfo
from pathlib import Path
from core.schemas import MetadataLayer
from core.constants import AI_SOFTWARE_KEYWORDS, NORMAL_FPS


def analyze_metadata(video_path: Path) -> MetadataLayer:
    """
    Analyze video metadata using ExifTool and pymediainfo.
    Returns MetadataLayer with score and flags.
    """
    flags = []
    details = {}
    
    # Extract with pymediainfo
    try:
        media_info = pymediainfo.MediaInfo.parse(str(video_path))
        video_track = next((t for t in media_info.tracks if t.track_type == "Video"), None)
        general_track = next((t for t in media_info.tracks if t.track_type == "General"), None)
        
        if video_track:
            fps = float(video_track.frame_rate) if video_track.frame_rate else None
            details["fps"] = fps
            details["codec"] = video_track.codec_id
            details["encoder"] = getattr(video_track, "encoded_library_name", None)
            
            # Check for odd framerate
            if fps and fps not in NORMAL_FPS:
                flags.append("odd_framerate")
                details["detected_fps"] = fps
    except Exception as e:
        flags.append("metadata_extraction_failed")
        details["error"] = str(e)
    
    # Extract EXIF with ExifTool
    try:
        exif_cmd = ["exiftool", "-j", str(video_path)]
        exif_output = subprocess.run(
            exif_cmd, 
            capture_output=True, 
            text=True, 
            check=True,
            timeout=10
        )
        exif_data = json.loads(exif_output.stdout)[0]
        
        # Check for AI software
        software = exif_data.get("Software", "").lower()
        if software:
            for keyword in AI_SOFTWARE_KEYWORDS:
                if keyword in software:
                    flags.append("ai_software_detected")
                    details["detected_software"] = exif_data.get("Software")
                    break
        
        # Check for camera metadata
        if not exif_data.get("Make") and not exif_data.get("Model"):
            flags.append("no_camera_metadata")
        else:
            details["camera_make"] = exif_data.get("Make")
            details["camera_model"] = exif_data.get("Model")
        
        details["exif"] = exif_data
        
    except (subprocess.CalledProcessError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
        flags.append("exif_extraction_failed")
        details["exif_error"] = str(e)
    
    # Compute score: each flag adds 0.2, max 1.0
    score = min(len(flags) * 0.2, 1.0)
    
    return MetadataLayer(
        score=score,
        flags=flags,
        details=details
    )

