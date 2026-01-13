"""FastAPI application endpoints."""
from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect, Form, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from core.schemas import VideoInput, FinalOutput, ImageInput, AudioInput, ImageOutput, AudioOutput
from core.utils import redis_client
from core.constants import REDIS_KEY_RESULT, REDIS_KEY_ERROR
from ingestion.tasks import ingest_video
from app.config import settings
from app.middleware import RateLimitMiddleware, ErrorHandlingMiddleware
import uuid as uuid_module
import json
import time
import asyncio
from pathlib import Path
import re
from typing import Optional


app = FastAPI(
    title="TruthLens API",
    version="1.0.0",
    description="AI-Generated Media Detection Platform"
)

# Serve static files
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Add custom middleware
app.add_middleware(ErrorHandlingMiddleware)
app.add_middleware(RateLimitMiddleware)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web interface."""
    index_path = Path(__file__).parent.parent / "static" / "index.html"
    if index_path.exists():
        return index_path.read_text()
    return HTMLResponse("<h1>TruthLens API</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.get("/health")
async def health():
    """Health check endpoint."""
    try:
        redis = redis_client()
        redis.ping()
        return {"status": "healthy", "redis": "connected"}
    except Exception:
        return {"status": "unhealthy", "error": "Redis connection failed"}


def sanitize_filename(filename: str) -> str:
    """Remove path components and dangerous characters from filename."""
    # Get just the filename, no directory components
    safe_name = Path(filename).name
    # Remove any remaining dangerous characters
    safe_name = re.sub(r'[^\w\-_\.]', '_', safe_name)
    # Limit length
    if len(safe_name) > 100:
        ext = Path(safe_name).suffix
        safe_name = safe_name[:96] + ext
    return safe_name


async def _analyze_video_impl(video_url: Optional[str] = None, file: UploadFile = None, use_hive: bool = True):
    """Internal implementation for video analysis."""
    from layers.hive_api import analyze_video_hive
    import os
    
    task_id = str(uuid_module.uuid4())
    start_time = time.time()
    
    # Check if Hive API is configured
    hive_key = os.environ.get("HIVE_API_KEY", "")
    use_hive = use_hive and bool(hive_key)
    
    try:
        if video_url:
            if use_hive:
                # Use Hive API directly with URL (synchronous, no Celery needed)
                result = analyze_video_hive(url=video_url)
                result["task_id"] = task_id
                result["processing_time_seconds"] = round(time.time() - start_time, 2)
                result["detection_method"] = "hive_api"
                return result
            
            # Fall back to Celery pipeline
            ingest_video.delay(task_id, url=video_url)
            return {"task_id": task_id, "status": "processing", "detection_method": "local_pipeline"}
            
        elif file and file.filename:
            safe_filename = sanitize_filename(file.filename)
            file_ext = Path(safe_filename).suffix.lower()
            
            if file_ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v"}:
                raise HTTPException(status_code=400, detail=f"Invalid file type: {file_ext}")
            
            tmp_path = settings.TMP_DIR / f"upload_{task_id}_{safe_filename}"
            with open(tmp_path, "wb") as f:
                content = await file.read()
                if len(content) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
                    raise HTTPException(
                        status_code=400, 
                        detail=f"File too large: max {settings.MAX_FILE_SIZE_MB}MB"
                    )
                f.write(content)
            
            if use_hive:
                # Use Hive API with file
                result = analyze_video_hive(file_path=tmp_path)
                result["task_id"] = task_id
                result["processing_time_seconds"] = round(time.time() - start_time, 2)
                result["detection_method"] = "hive_api"
                
                # Cleanup
                if tmp_path.exists():
                    tmp_path.unlink()
                
                return result
            
            # Fall back to Celery pipeline
            ingest_video.delay(task_id, file_name=str(tmp_path))
            return {"task_id": task_id, "status": "processing", "detection_method": "local_pipeline"}
        else:
            raise HTTPException(status_code=400, detail="Either url or file must be provided")
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start analysis: {str(e)}")


@app.post("/analyze/video")
async def analyze_video(
    file: UploadFile = File(default=None),
    url: Optional[str] = Form(default=None)
):
    """
    Accept video file upload or URL via form data.
    Use /analyze/video/url for JSON body with URL.
    """
    return await _analyze_video_impl(video_url=url, file=file)


@app.post("/analyze/video/url")
async def analyze_video_url(input_data: VideoInput):
    """
    Accept video URL via JSON body.
    """
    if not input_data.url:
        raise HTTPException(status_code=400, detail="URL is required")
    return await _analyze_video_impl(video_url=str(input_data.url))


def validate_task_id(task_id: str) -> bool:
    """Validate that task_id is a valid UUID."""
    try:
        uuid_module.UUID(task_id)
        return True
    except ValueError:
        return False


# ============== IMAGE ANALYSIS ==============

async def _analyze_image_impl(image_url: Optional[str] = None, file: UploadFile = None, use_hive: bool = True):
    """Internal implementation for image analysis."""
    from layers.hive_api import analyze_image_hive
    from layers.image.analyzer import analyze_image as run_local_analysis
    import httpx
    import os
    
    task_id = str(uuid_module.uuid4())
    image_path = None
    start_time = time.time()
    
    # Check if Hive API is configured
    hive_key = os.environ.get("HIVE_API_KEY", "")
    use_hive = use_hive and bool(hive_key)
    
    try:
        if image_url:
            if use_hive:
                # Use Hive API directly with URL (no download needed)
                result = analyze_image_hive(url=image_url)
                result["task_id"] = task_id
                result["processing_time_seconds"] = round(time.time() - start_time, 2)
                result["detection_method"] = "hive_api"
                return result
            
            # Download for local analysis
            headers = {"User-Agent": "TruthLens/1.0 (AI Media Detection; https://github.com/truthlens)"}
            async with httpx.AsyncClient(timeout=30, follow_redirects=True, headers=headers) as client:
                response = await client.get(image_url)
                response.raise_for_status()
                
                content_type = response.headers.get("content-type", "")
                if "jpeg" in content_type or "jpg" in content_type:
                    ext = ".jpg"
                elif "png" in content_type:
                    ext = ".png"
                elif "webp" in content_type:
                    ext = ".webp"
                elif "gif" in content_type:
                    ext = ".gif"
                else:
                    url_path = Path(image_url.split("?")[0])
                    ext = url_path.suffix.lower() if url_path.suffix else ".jpg"
                
                image_path = settings.TMP_DIR / f"image_{task_id}{ext}"
                with open(image_path, "wb") as f:
                    f.write(response.content)
                    
        elif file and file.filename:
            safe_filename = sanitize_filename(file.filename)
            file_ext = Path(safe_filename).suffix.lower()
            
            if file_ext not in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff"}:
                raise HTTPException(status_code=400, detail=f"Invalid image type: {file_ext}")
            
            image_path = settings.TMP_DIR / f"image_{task_id}_{safe_filename}"
            content = await file.read()
            
            if len(content) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
                raise HTTPException(status_code=400, detail=f"File too large: max {settings.MAX_FILE_SIZE_MB}MB")
            
            with open(image_path, "wb") as f:
                f.write(content)
        else:
            raise HTTPException(status_code=400, detail="Either url or file must be provided")
        
        # Run analysis (Hive for file, or local fallback)
        if use_hive and image_path:
            result = analyze_image_hive(file_path=image_path)
            result["detection_method"] = "hive_api"
        else:
            result = run_local_analysis(image_path)
            result["detection_method"] = "local"
        
        result["task_id"] = task_id
        result["processing_time_seconds"] = round(time.time() - start_time, 2)
        
        # Cleanup
        if image_path and image_path.exists():
            image_path.unlink()
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        if image_path and image_path.exists():
            image_path.unlink()
        raise HTTPException(status_code=500, detail=f"Image analysis failed: {str(e)}")


@app.post("/analyze/image")
async def analyze_image(
    file: UploadFile = File(default=None),
    url: Optional[str] = Form(default=None)
):
    """
    Analyze an image for AI-generation indicators (form data).
    Use /analyze/image/url for JSON body with URL.
    """
    return await _analyze_image_impl(image_url=url, file=file)


@app.post("/analyze/image/url")
async def analyze_image_url(input_data: ImageInput):
    """
    Analyze an image from URL (JSON body).
    """
    if not input_data.url:
        raise HTTPException(status_code=400, detail="URL is required")
    return await _analyze_image_impl(image_url=str(input_data.url))


# ============== AUDIO ANALYSIS ==============

async def _analyze_audio_impl(audio_url: Optional[str] = None, file: UploadFile = None, use_hive: bool = True):
    """Internal implementation for audio analysis."""
    from layers.hive_api import analyze_audio_hive
    from layers.audio.analyzer import analyze_audio as run_local_analysis
    import httpx
    import os
    
    task_id = str(uuid_module.uuid4())
    audio_path = None
    start_time = time.time()
    
    # Check if Hive API is configured
    hive_key = os.environ.get("HIVE_API_KEY", "")
    use_hive = use_hive and bool(hive_key)
    
    try:
        if audio_url:
            if use_hive:
                # Use Hive API directly with URL
                result = analyze_audio_hive(url=audio_url)
                result["task_id"] = task_id
                result["processing_time_seconds"] = round(time.time() - start_time, 2)
                result["detection_method"] = "hive_api"
                return result
            
            # Download for local analysis
            headers = {"User-Agent": "TruthLens/1.0 (AI Media Detection; https://github.com/truthlens)"}
            async with httpx.AsyncClient(timeout=60, follow_redirects=True, headers=headers) as client:
                response = await client.get(audio_url)
                response.raise_for_status()
                
                content_type = response.headers.get("content-type", "")
                if "mpeg" in content_type or "mp3" in content_type:
                    ext = ".mp3"
                elif "wav" in content_type:
                    ext = ".wav"
                elif "ogg" in content_type:
                    ext = ".ogg"
                elif "flac" in content_type:
                    ext = ".flac"
                elif "m4a" in content_type or "mp4" in content_type:
                    ext = ".m4a"
                else:
                    url_path = Path(audio_url.split("?")[0])
                    ext = url_path.suffix.lower() if url_path.suffix else ".mp3"
                
                audio_path = settings.TMP_DIR / f"audio_{task_id}{ext}"
                with open(audio_path, "wb") as f:
                    f.write(response.content)
                    
        elif file and file.filename:
            safe_filename = sanitize_filename(file.filename)
            file_ext = Path(safe_filename).suffix.lower()
            
            if file_ext not in {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma", ".aiff"}:
                raise HTTPException(status_code=400, detail=f"Invalid audio type: {file_ext}")
            
            audio_path = settings.TMP_DIR / f"audio_{task_id}_{safe_filename}"
            content = await file.read()
            
            if len(content) > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
                raise HTTPException(status_code=400, detail=f"File too large: max {settings.MAX_FILE_SIZE_MB}MB")
            
            with open(audio_path, "wb") as f:
                f.write(content)
        else:
            raise HTTPException(status_code=400, detail="Either url or file must be provided")
        
        # Run analysis (Hive for file, or local fallback)
        if use_hive and audio_path:
            result = analyze_audio_hive(file_path=audio_path)
            result["detection_method"] = "hive_api"
        else:
            result = run_local_analysis(audio_path)
            result["detection_method"] = "local"
        
        result["task_id"] = task_id
        result["processing_time_seconds"] = round(time.time() - start_time, 2)
        
        # Cleanup
        if audio_path and audio_path.exists():
            audio_path.unlink()
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        if audio_path and audio_path.exists():
            audio_path.unlink()
        raise HTTPException(status_code=500, detail=f"Audio analysis failed: {str(e)}")


@app.post("/analyze/audio")
async def analyze_audio(
    file: UploadFile = File(default=None),
    url: Optional[str] = Form(default=None)
):
    """
    Analyze audio for synthetic speech/AI-generation indicators (form data).
    Use /analyze/audio/url for JSON body with URL.
    """
    return await _analyze_audio_impl(audio_url=url, file=file)


@app.post("/analyze/audio/url")
async def analyze_audio_url(input_data: AudioInput):
    """
    Analyze audio from URL (JSON body).
    """
    if not input_data.url:
        raise HTTPException(status_code=400, detail="URL is required")
    return await _analyze_audio_impl(audio_url=str(input_data.url))


@app.get("/tasks/{task_id}")
async def get_task_result(task_id: str):
    """
    Poll for analysis result.
    """
    # Validate task_id format to prevent injection
    if not validate_task_id(task_id):
        raise HTTPException(status_code=400, detail="Invalid task ID format")
    
    redis = redis_client()
    
    # Check for error - return as JSON, not HTTP error
    error = redis.get(REDIS_KEY_ERROR.format(task_id=task_id))
    if error:
        return {
            "status": "error",
            "task_id": task_id,
            "error": error,
            "overall_score": 0,
            "label": "Analysis Failed",
            "explanations": [f"Error: {error[:200]}..." if len(error) > 200 else error]
        }
    
    # Check for layer-specific errors
    for layer in ["metadata", "neural", "behavioral", "ensemble"]:
        layer_error = redis.get(f"{REDIS_KEY_ERROR.format(task_id=task_id)}:{layer}")
        if layer_error:
            return {
                "status": "error",
                "task_id": task_id,
                "error": layer_error,
                "layer": layer,
                "overall_score": 0,
                "label": f"Error in {layer} analysis"
            }
    
    # Check for result
    result_json = redis.get(REDIS_KEY_RESULT.format(task_id=task_id))
    if result_json:
        try:
            result = FinalOutput.model_validate_json(result_json)
            return result.model_dump()
        except Exception as e:
            return {
                "status": "error",
                "task_id": task_id,
                "error": f"Invalid result format: {str(e)}",
                "overall_score": 0,
                "label": "Result Parse Error"
            }
    
    # Still processing
    return {"status": "processing", "task_id": task_id}


@app.websocket("/ws/results")
async def websocket_results(websocket: WebSocket):
    """
    WebSocket endpoint for real-time result delivery.
    """
    await websocket.accept()
    
    try:
        # Receive task_id
        data = await websocket.receive_json()
        task_id = data.get("task_id")
        
        if not task_id:
            await websocket.close(code=1008, reason="Missing task_id")
            return
        
        # Poll Redis until result appears
        redis = redis_client()
        start_time = time.time()
        timeout = 300  # 5 minutes
        
        while time.time() - start_time < timeout:
            # Check for errors
            error = redis.get(REDIS_KEY_ERROR.format(task_id=task_id))
            if error:
                await websocket.send_json({
                    "status": "error",
                    "task_id": task_id,
                    "error": error
                })
                await websocket.close()
                return
            
            # Check for result
            result_json = redis.get(REDIS_KEY_RESULT.format(task_id=task_id))
            if result_json:
                try:
                    result = FinalOutput.model_validate_json(result_json)
                    await websocket.send_json(result.model_dump())
                    await websocket.close()
                    return
                except Exception as e:
                    await websocket.send_json({
                        "status": "error",
                        "task_id": task_id,
                        "error": f"Invalid result format: {str(e)}"
                    })
                    await websocket.close()
                    return
            
            await asyncio.sleep(1)  # Poll every second
        
        # Timeout
        await websocket.send_json({
            "status": "timeout",
            "task_id": task_id,
            "message": "Analysis timed out after 5 minutes"
        })
        await websocket.close()
        
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.close(code=1011, reason=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD
    )

