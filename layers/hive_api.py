"""
Hive AI API integration for AI-generated content detection.

Hive provides production-grade detection for:
- AI-generated images (Midjourney, DALL-E, Stable Diffusion, etc.)
- Deepfake videos
- Synthetic audio/voice cloning

API Documentation: https://docs.thehive.ai/docs/ai-generated-media-detection
"""
import httpx
import base64
from pathlib import Path
from typing import Dict, Any, Optional, List
import json
import os

# Hive API endpoints
HIVE_API_V2_URL = "https://api.thehive.ai/api/v2/task/sync"
HIVE_API_V3_URL = "https://api.thehive.ai/api/v3/task/sync"

# Get API keys from environment
# V2: Single API key (Token format)
# V3: Access Key ID + Secret Key pair
HIVE_API_KEY = os.environ.get("HIVE_API_KEY", "")  # V2 key
HIVE_ACCESS_KEY = os.environ.get("HIVE_ACCESS_KEY", "")  # V3 Access Key ID
HIVE_SECRET_KEY = os.environ.get("HIVE_SECRET_KEY", "")  # V3 Secret Key


def get_hive_credentials() -> dict:
    """Get Hive API credentials from environment or config."""
    credentials = {
        "api_key": os.environ.get("HIVE_API_KEY", ""),
        "access_key": os.environ.get("HIVE_ACCESS_KEY", ""),
        "secret_key": os.environ.get("HIVE_SECRET_KEY", "")
    }
    
    # Try loading from .env files
    env_paths = [
        Path(__file__).parent.parent / ".env",
        Path(__file__).parent.parent.parent / ".env"
    ]
    
    for env_path in env_paths:
        if env_path.exists():
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("HIVE_API_KEY=") and not credentials["api_key"]:
                        credentials["api_key"] = line.split("=", 1)[1].strip('"\'')
                    elif line.startswith("HIVE_ACCESS_KEY=") and not credentials["access_key"]:
                        credentials["access_key"] = line.split("=", 1)[1].strip('"\'')
                    elif line.startswith("HIVE_SECRET_KEY=") and not credentials["secret_key"]:
                        credentials["secret_key"] = line.split("=", 1)[1].strip('"\'')
    
    return credentials


def analyze_with_hive(
    file_path: Optional[Path] = None,
    url: Optional[str] = None,
    media_type: str = "image"
) -> Dict[str, Any]:
    """
    Analyze media using Hive AI API.
    
    Args:
        file_path: Path to local file
        url: URL to media file
        media_type: "image", "video", or "audio"
    
    Returns:
        Dict with analysis results including:
        - overall_score: 0-1 probability of AI generation
        - label: Human-readable verdict
        - details: Raw Hive API response
        - analysis_steps: Step-by-step reasoning
    """
    creds = get_hive_credentials()
    
    steps = []
    
    # Determine which API version to use based on available credentials
    use_v3 = bool(creds["access_key"] and creds["secret_key"])
    use_v2 = bool(creds["api_key"])
    
    if not use_v3 and not use_v2:
        return {
            "overall_score": 0.0,
            "label": "API Key Missing",
            "error": "Hive API credentials not configured. Get them at https://thehive.ai",
            "layer_scores": {},
            "detected_artifacts": ["api_key_missing"],
            "explanations": ["Hive API credentials not configured. Set HIVE_ACCESS_KEY + HIVE_SECRET_KEY (V3) or HIVE_API_KEY (V2)."],
            "analysis_steps": [{
                "step": "error",
                "action": "❌ Hive API credentials not configured",
                "reasoning": "Get your API keys at https://thehive.ai. For V3: set HIVE_ACCESS_KEY and HIVE_SECRET_KEY. For V2: set HIVE_API_KEY."
            }]
        }
    
    # Choose API version and set headers
    if use_v3:
        api_url = HIVE_API_V3_URL
        # V3 uses Access Key ID in Authorization header
        headers = {
            "Authorization": f"Token {creds['access_key']}",
            "Accept": "application/json"
        }
        steps.append({
            "step": "start",
            "action": f"🔍 Starting Hive AI V3 analysis for {media_type}",
            "reasoning": "Using Hive's V3 Playground API"
        })
    else:
        api_url = HIVE_API_V2_URL
        headers = {
            "Authorization": f"Token {creds['api_key']}",
            "Accept": "application/json"
        }
        steps.append({
            "step": "start",
            "action": f"🔍 Starting Hive AI V2 analysis for {media_type}",
            "reasoning": "Using Hive's V2 Enterprise API"
        })
    
    try:
        # Prepare request based on input type
        if file_path:
            steps.append({
                "step": "upload",
                "action": f"📤 Uploading {media_type} to Hive AI",
                "reasoning": f"File: {file_path.name}"
            })
            
            with open(file_path, "rb") as f:
                file_content = f.read()
            
            # Use multipart form for file upload
            files = {
                "media": (file_path.name, file_content, _get_mime_type(file_path))
            }
            
            with httpx.Client(timeout=120) as client:
                response = client.post(
                    api_url,
                    headers=headers,
                    files=files
                )
        elif url:
            steps.append({
                "step": "fetch",
                "action": f"🌐 Sending URL to Hive AI",
                "reasoning": f"URL: {url[:50]}..."
            })
            
            data = {"url": url}
            
            with httpx.Client(timeout=120) as client:
                response = client.post(
                    api_url,
                    headers=headers,
                    json=data
                )
        else:
            return {
                "overall_score": 0.0,
                "label": "No Input",
                "error": "Either file_path or url must be provided",
                "layer_scores": {},
                "detected_artifacts": [],
                "explanations": ["No media provided for analysis"],
                "analysis_steps": steps
            }
        
        steps.append({
            "step": "api_response",
            "action": f"📡 Received response from Hive AI (status: {response.status_code})",
            "reasoning": "Processing detection results"
        })
        
        if response.status_code != 200:
            error_msg = response.text[:200]
            steps.append({
                "step": "error",
                "action": f"❌ API Error: {response.status_code}",
                "reasoning": error_msg
            })
            return {
                "overall_score": 0.0,
                "label": "API Error",
                "error": f"Hive API returned {response.status_code}: {error_msg}",
                "layer_scores": {},
                "detected_artifacts": ["api_error"],
                "explanations": [f"API Error: {error_msg}"],
                "analysis_steps": steps
            }
        
        result = response.json()
        
        # Parse Hive response
        return _parse_hive_response(result, media_type, steps)
        
    except httpx.TimeoutException:
        steps.append({
            "step": "error",
            "action": "❌ Request timed out",
            "reasoning": "Hive API took too long to respond"
        })
        return {
            "overall_score": 0.0,
            "label": "Timeout",
            "error": "Hive API request timed out",
            "layer_scores": {},
            "detected_artifacts": ["timeout"],
            "explanations": ["Analysis timed out"],
            "analysis_steps": steps
        }
    except Exception as e:
        steps.append({
            "step": "error",
            "action": f"❌ Error: {str(e)[:100]}",
            "reasoning": "Unexpected error during analysis"
        })
        return {
            "overall_score": 0.0,
            "label": "Error",
            "error": str(e),
            "layer_scores": {},
            "detected_artifacts": ["error"],
            "explanations": [f"Error: {str(e)[:200]}"],
            "analysis_steps": steps
        }


def _get_mime_type(file_path: Path) -> str:
    """Get MIME type from file extension."""
    ext = file_path.suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
    }
    return mime_types.get(ext, "application/octet-stream")


def _parse_hive_response(result: Dict[str, Any], media_type: str, steps: List[Dict]) -> Dict[str, Any]:
    """Parse Hive API response into standardized format."""
    
    # Hive response structure varies by model
    # Common structure: {"status": [...], "output": [...]}
    
    overall_score = 0.0
    detected_artifacts = []
    explanations = []
    layer_scores = {}
    
    try:
        status = result.get("status", [])
        output = result.get("output", [])
        
        if not output:
            steps.append({
                "step": "parse_error",
                "action": "⚠️ Empty response from Hive",
                "reasoning": "No detection results returned"
            })
            return {
                "overall_score": 0.0,
                "label": "No Results",
                "error": "Hive returned empty results",
                "layer_scores": {},
                "detected_artifacts": [],
                "explanations": ["No detection results"],
                "analysis_steps": steps,
                "raw_response": result
            }
        
        # Process each output item
        for item in output:
            classes = item.get("classes", [])
            
            for cls in classes:
                class_name = cls.get("class", "")
                score = cls.get("score", 0.0)
                
                # AI-generated detection classes
                if "ai_generated" in class_name.lower():
                    layer_scores["ai_generated"] = score
                    if score > 0.5:
                        detected_artifacts.append("ai_generated_content")
                        steps.append({
                            "step": "ai_detection",
                            "action": f"⚠️ AI-generated content detected: {score:.1%}",
                            "impact": f"+{score*100:.0f}% AI score",
                            "reasoning": "Hive's AI detection model found synthetic patterns"
                        })
                    else:
                        steps.append({
                            "step": "ai_detection",
                            "action": f"✓ Low AI-generation probability: {score:.1%}",
                            "impact": "No significant AI indicators",
                            "reasoning": "Content appears authentic"
                        })
                
                # Deepfake detection
                elif "deepfake" in class_name.lower():
                    layer_scores["deepfake"] = score
                    if score > 0.5:
                        detected_artifacts.append("deepfake_detected")
                        steps.append({
                            "step": "deepfake_detection",
                            "action": f"⚠️ Deepfake indicators: {score:.1%}",
                            "impact": f"+{score*100:.0f}% AI score",
                            "reasoning": "Face manipulation or synthetic face detected"
                        })
                
                # Specific AI models
                elif any(model in class_name.lower() for model in ["midjourney", "dall-e", "stable_diffusion", "sd", "flux"]):
                    layer_scores[class_name] = score
                    if score > 0.3:
                        detected_artifacts.append(f"model:{class_name}")
                        steps.append({
                            "step": "model_detection",
                            "action": f"🔍 {class_name} detected: {score:.1%}",
                            "reasoning": f"Patterns consistent with {class_name}"
                        })
                
                # Not AI-generated (authentic)
                elif "not_ai" in class_name.lower() or "authentic" in class_name.lower():
                    layer_scores["authentic"] = score
        
        # Calculate overall score
        if "ai_generated" in layer_scores:
            overall_score = layer_scores["ai_generated"]
        elif "deepfake" in layer_scores:
            overall_score = layer_scores["deepfake"]
        elif layer_scores:
            # Average of all AI-related scores
            ai_scores = [v for k, v in layer_scores.items() if k != "authentic"]
            overall_score = sum(ai_scores) / len(ai_scores) if ai_scores else 0.0
        
        # Determine label
        if overall_score < 0.3:
            label = "Likely Authentic"
            explanations.append("No significant AI generation indicators detected")
        elif overall_score < 0.6:
            label = "Uncertain"
            explanations.append("Some AI indicators detected but inconclusive")
        elif overall_score < 0.8:
            label = "Likely AI-Generated"
            explanations.append("Strong indicators of AI generation")
        else:
            label = "High Confidence AI"
            explanations.append("Very high confidence of AI generation")
        
        if detected_artifacts:
            explanations.append(f"Detected: {', '.join(detected_artifacts)}")
        
        steps.append({
            "step": "final_result",
            "action": f"═══ FINAL RESULT: {overall_score:.0%} AI probability → {label} ═══",
            "reasoning": f"Based on Hive AI analysis of {media_type}"
        })
        
        return {
            "overall_score": round(overall_score, 3),
            "label": label,
            "layer_scores": {k: round(v, 3) for k, v in layer_scores.items()},
            "detected_artifacts": detected_artifacts,
            "explanations": explanations,
            "analysis_steps": steps,
            "raw_response": result
        }
        
    except Exception as e:
        steps.append({
            "step": "parse_error",
            "action": f"⚠️ Error parsing response: {str(e)[:100]}",
            "reasoning": "Unexpected response format"
        })
        return {
            "overall_score": 0.0,
            "label": "Parse Error",
            "error": f"Failed to parse Hive response: {str(e)}",
            "layer_scores": {},
            "detected_artifacts": [],
            "explanations": [f"Parse error: {str(e)[:100]}"],
            "analysis_steps": steps,
            "raw_response": result
        }


# Convenience functions for specific media types
def analyze_image_hive(file_path: Optional[Path] = None, url: Optional[str] = None) -> Dict[str, Any]:
    """Analyze image using Hive AI."""
    return analyze_with_hive(file_path=file_path, url=url, media_type="image")


def analyze_video_hive(file_path: Optional[Path] = None, url: Optional[str] = None) -> Dict[str, Any]:
    """Analyze video using Hive AI."""
    return analyze_with_hive(file_path=file_path, url=url, media_type="video")


def analyze_audio_hive(file_path: Optional[Path] = None, url: Optional[str] = None) -> Dict[str, Any]:
    """Analyze audio using Hive AI."""
    return analyze_with_hive(file_path=file_path, url=url, media_type="audio")

