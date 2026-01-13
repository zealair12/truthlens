# TruthLens Backend

AI-Generated Media Detection Platform - Backend API

## Overview

TruthLens detects AI-generated content in **images, audio, and video** using:

### With Hive AI API (Recommended)
- **Production-grade detection** for Midjourney, DALL-E, Stable Diffusion, Flux, etc.
- **Deepfake video detection**
- **Synthetic voice/audio detection**
- Fast, accurate, and maintained by Hive's team

### Local Fallback (Without API Key)
1. **Metadata Analysis** - Detects AI software signatures in EXIF data
2. **Artifact Analysis** - Noise patterns, color banding, FFT analysis
3. **Face Analysis** - Symmetry, skin texture (for images with faces)
4. **Neural Network Analysis** - Visual and audio deepfake detection (video only)
5. **Behavioral Analysis** - Blink rate, lip-sync (video only)

## Architecture

- **FastAPI** - REST API and WebSocket endpoints
- **Hive AI** - Production AI detection (optional but recommended)
- **Celery** - Asynchronous task processing (for local video pipeline)
- **Redis** - Message broker and result storage
- **MediaPipe** - Face detection and landmarks

## Quick Start

### Prerequisites

- Python 3.11+
- Redis
- FFmpeg
- ExifTool

### Installation

```bash
# Clone repository
cd truthlens-backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install system dependencies (macOS)
brew install redis ffmpeg exiftool mediainfo

# Download MediaPipe models (for local face detection)
mkdir -p models
curl -L -o models/face_landmarker.task "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
curl -L -o models/face_detector.tflite "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

# Copy environment file
cp env.example .env
# Edit .env with your Hive API key (get one at https://thehive.ai)
```

### Configure Hive API (Recommended)

1. Sign up at [https://thehive.ai](https://thehive.ai)
2. Get your API key
3. Add to `.env`:
   ```
   HIVE_API_KEY=your_api_key_here
   ```

Without the Hive API key, TruthLens will use local analysis (less accurate).

### Running Locally

```bash
# Terminal 1: Start Redis
redis-server

# Terminal 2: Start Celery worker
celery -A core.celery_app worker --loglevel=info

# Terminal 3: Start API server
uvicorn app.main:app --reload
```

### Running with Docker

```bash
docker-compose up -d
```

## API Endpoints

### POST /analyze/image/url

Analyze an image from URL.

```bash
curl -X POST http://localhost:8000/analyze/image/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/image.jpg"}'
```

**Response (immediate with Hive API):**
```json
{
  "overall_score": 0.92,
  "label": "High Confidence AI",
  "layer_scores": {"ai_generated": 0.92},
  "detected_artifacts": ["ai_generated_content", "model:midjourney"],
  "explanations": ["Very high confidence of AI generation"],
  "task_id": "uuid-here",
  "processing_time_seconds": 2.1,
  "detection_method": "hive_api"
}
```

### POST /analyze/audio/url

Analyze audio for synthetic speech.

```bash
curl -X POST http://localhost:8000/analyze/audio/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/audio.mp3"}'
```

### POST /analyze/video/url

Analyze a video from URL.

```bash
curl -X POST http://localhost:8000/analyze/video/url \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/video.mp4"}'
```

### File Uploads

All endpoints also support file uploads:

```bash
# Image
curl -X POST http://localhost:8000/analyze/image -F "file=@image.jpg"

# Audio  
curl -X POST http://localhost:8000/analyze/audio -F "file=@audio.mp3"

# Video
curl -X POST http://localhost:8000/analyze/video -F "file=@video.mp4"
```

### GET /tasks/{task_id}

Poll for analysis results.

```bash
curl http://localhost:8000/tasks/{task_id}
```

**Response (processing):**
```json
{
  "status": "processing",
  "task_id": "uuid-here"
}
```

**Response (complete):**
```json
{
  "overall_score": 0.65,
  "label": "Likely AI-Generated",
  "layer_scores": {
    "metadata": 0.4,
    "neural_visual": 0.7,
    "neural_audio": 0.6,
    "neural_fusion": 0.66,
    "behavioral": 0.7
  },
  "conditions": [],
  "explanations": [
    "Metadata analysis detected: ai_software_detected",
    "Neural network analysis indicates strong AI generation patterns.",
    "Behavioral analysis found: low_blink_rate, lip_sync_mismatch"
  ],
  "task_id": "uuid-here",
  "processing_time_seconds": 45.2
}
```

### WebSocket /ws/results

Real-time result delivery.

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/results');
ws.send(JSON.stringify({ task_id: 'uuid-here' }));
ws.onmessage = (event) => {
  const result = JSON.parse(event.data);
  console.log(result);
};
```

### GET /health

Health check endpoint.

```bash
curl http://localhost:8000/health
```

## Project Structure

```
truthlens-backend/
├── app/              # FastAPI application
│   ├── main.py       # API endpoints
│   ├── config.py    # Settings
│   └── middleware.py # Rate limiting, error handling
├── core/             # Shared infrastructure
│   ├── schemas.py    # Pydantic models
│   ├── celery_app.py # Celery configuration
│   ├── utils.py      # Helper functions
│   └── constants.py  # Constants
├── ingestion/        # Video ingestion layer
├── layers/           # Detection layers
│   ├── metadata/     # Layer 1: Metadata analysis
│   ├── neural/       # Layer 2: Neural networks
│   └── behavioral/   # Layer 3: Behavioral analysis
├── ensemble/         # Fusion layer
├── storage/          # Cleanup and caching
└── tests/            # Test files
```

## Configuration

Edit `.env` file or set environment variables:

- `REDIS_URL` - Redis connection string
- `TMP_DIR` - Temporary file directory
- `MAX_VIDEO_DURATION` - Max video length in seconds (default: 30)
- `MAX_FILE_SIZE_MB` - Max file size in MB (default: 100)
- `RATE_LIMIT_ENABLED` - Enable rate limiting (default: true)
- `RATE_LIMIT_REQUESTS` - Requests per window (default: 10)
- `RATE_LIMIT_WINDOW` - Window in seconds (default: 60)

## Model Weights

Place pre-trained model weights in `models/` directory:

- `mesonet_weights.pth` - MesoNet visual model
- `audio_model.pth` - Audio deepfake detection model

If weights are not found, models will use random initialization (for testing only).

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

```bash
# Install pre-commit hooks (optional)
pip install black flake8
black .
flake8 .
```

## Production Deployment

1. Set `API_RELOAD=false` in `.env`
2. Use multiple Celery workers: `celery -A core.celery_app worker --concurrency=4`
3. Use Redis Sentinel for high availability
4. Set up monitoring for Redis memory usage
5. Configure proper CORS origins

## License

MIT License

## Contributing

See CONTRIBUTING.md for guidelines.

