"""Image analysis for AI-generated image detection with detailed reasoning."""
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import subprocess
import json
from PIL import Image
from PIL.ExifTags import TAGS
import hashlib

# Model paths
MODELS_DIR = Path(__file__).parent.parent.parent / "models"
FACE_DETECTOR_MODEL = MODELS_DIR / "face_detector.tflite"

# AI software keywords to detect in metadata
AI_SOFTWARE_KEYWORDS = [
    "stable diffusion", "midjourney", "dall-e", "dalle", "openai",
    "runway", "leonardo", "adobe firefly", "firefly", "bing image creator",
    "nightcafe", "artbreeder", "deepai", "craiyon", "jasper art",
    "starryai", "wombo", "dream", "novelai", "invoke ai", "automatic1111",
    "comfyui", "fooocus", "sdxl", "flux", "imagen", "parti"
]


def extract_image_metadata(image_path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Extract metadata from image using ExifTool and PIL.
    Returns (metadata dict, analysis steps).
    """
    steps = []
    metadata = {
        "software": None,
        "camera_make": None,
        "camera_model": None,
        "creation_date": None,
        "gps_data": False,
        "has_thumbnail": False,
        "color_profile": None,
        "raw_exif": {}
    }
    
    steps.append({
        "step": "metadata_extraction",
        "action": "Reading image metadata using ExifTool",
        "reasoning": "Real photos contain camera metadata (make, model, GPS). AI images typically lack this."
    })
    
    # Try ExifTool first (more comprehensive)
    try:
        result = subprocess.run(
            ["exiftool", "-json", str(image_path)],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            exif_data = json.loads(result.stdout)
            if exif_data:
                data = exif_data[0]
                metadata["software"] = data.get("Software", data.get("Creator", data.get("XMP:Creator")))
                metadata["camera_make"] = data.get("Make")
                metadata["camera_model"] = data.get("Model")
                metadata["creation_date"] = data.get("CreateDate", data.get("DateTimeOriginal"))
                metadata["gps_data"] = "GPSLatitude" in data or "GPSLongitude" in data
                metadata["has_thumbnail"] = "ThumbnailImage" in data
                metadata["color_profile"] = data.get("ProfileDescription", data.get("ICCProfileName"))
                metadata["raw_exif"] = data
                
                fields_found = sum([1 for v in [metadata["software"], metadata["camera_make"], 
                                                metadata["camera_model"], metadata["creation_date"]] if v])
                steps.append({
                    "step": "metadata_result",
                    "action": f"Found {fields_found} metadata fields",
                    "details": {
                        "software": metadata["software"],
                        "camera": f"{metadata['camera_make']} {metadata['camera_model']}".strip() if metadata["camera_make"] else None,
                        "has_gps": metadata["gps_data"],
                        "creation_date": metadata["creation_date"]
                    },
                    "reasoning": "More metadata = more likely real photo. Missing metadata is suspicious."
                })
    except Exception as e:
        steps.append({
            "step": "metadata_error",
            "action": f"ExifTool extraction failed: {str(e)[:50]}",
            "reasoning": "Falling back to PIL for basic metadata."
        })
    
    # Fallback to PIL
    try:
        with Image.open(image_path) as img:
            exif = img._getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if tag == "Software" and not metadata["software"]:
                        metadata["software"] = str(value)
                    elif tag == "Make" and not metadata["camera_make"]:
                        metadata["camera_make"] = str(value)
                    elif tag == "Model" and not metadata["camera_model"]:
                        metadata["camera_model"] = str(value)
    except Exception:
        pass
    
    return metadata, steps


def analyze_metadata_score(metadata: Dict[str, Any]) -> Tuple[float, List[str], List[Dict[str, Any]]]:
    """
    Analyze metadata for AI generation indicators.
    Returns (score, flags, steps).
    """
    score = 0.0
    flags = []
    steps = []
    
    # Check software field for AI tools
    software = (metadata.get("software") or "").lower()
    
    steps.append({
        "step": "check_ai_software",
        "action": f"Checking software field: '{software or 'None'}'",
        "reasoning": "AI-generated images often have software tags like 'Stable Diffusion', 'Midjourney', etc."
    })
    
    for keyword in AI_SOFTWARE_KEYWORDS:
        if keyword in software:
            score += 0.4
            flags.append(f"ai_software_detected:{keyword}")
            steps.append({
                "step": "ai_software_found",
                "action": f"⚠️ DETECTED: AI software '{keyword}' in metadata",
                "impact": "+40% AI score",
                "reasoning": "Direct evidence of AI generation tool usage."
            })
            break
    
    if not any("ai_software" in f for f in flags):
        steps.append({
            "step": "ai_software_clear",
            "action": "✓ No AI software signatures found in metadata",
            "impact": "No change",
            "reasoning": "No direct evidence of AI tools."
        })
    
    # No camera metadata is suspicious for photos
    steps.append({
        "step": "check_camera_metadata",
        "action": f"Checking camera info: Make='{metadata.get('camera_make') or 'None'}', Model='{metadata.get('camera_model') or 'None'}'",
        "reasoning": "Real photos from cameras/phones have manufacturer info. AI images don't."
    })
    
    if not metadata.get("camera_make") and not metadata.get("camera_model"):
        score += 0.15
        flags.append("no_camera_metadata")
        steps.append({
            "step": "no_camera_found",
            "action": "⚠️ No camera metadata found",
            "impact": "+15% AI score",
            "reasoning": "Missing camera info suggests non-camera origin (could be AI, screenshot, or edited)."
        })
    else:
        steps.append({
            "step": "camera_found",
            "action": f"✓ Camera detected: {metadata.get('camera_make')} {metadata.get('camera_model')}",
            "impact": "No change (authentic indicator)",
            "reasoning": "Camera metadata suggests real photograph."
        })
    
    # No GPS data
    steps.append({
        "step": "check_gps",
        "action": f"Checking GPS data: {'Present' if metadata.get('gps_data') else 'Not found'}",
        "reasoning": "Many real photos have GPS coordinates from phone/camera."
    })
    
    if not metadata.get("gps_data"):
        score += 0.05
        flags.append("no_gps_data")
        steps.append({
            "step": "no_gps",
            "action": "⚠️ No GPS coordinates",
            "impact": "+5% AI score",
            "reasoning": "Minor indicator - GPS can be stripped for privacy."
        })
    
    # No creation date
    if not metadata.get("creation_date"):
        score += 0.1
        flags.append("no_creation_date")
        steps.append({
            "step": "no_date",
            "action": "⚠️ No creation date in metadata",
            "impact": "+10% AI score",
            "reasoning": "Real photos usually have timestamps."
        })
    
    return min(score, 1.0), flags, steps


def analyze_image_artifacts(image_path: Path) -> Tuple[float, List[str], List[Dict[str, Any]]]:
    """
    Analyze image for visual artifacts common in AI-generated images.
    Returns (score, artifacts_found, steps).
    """
    artifacts = []
    score = 0.0
    steps = []
    
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return 0.0, ["image_load_failed"], [{"step": "error", "action": "Failed to load image"}]
        
        h, w = img.shape[:2]
        total_pixels = h * w
        
        steps.append({
            "step": "load_image",
            "action": f"Loaded image: {w}x{h} pixels ({total_pixels:,} total)",
            "reasoning": "Analyzing pixel-level patterns for AI artifacts."
        })
        
        # Convert to different color spaces
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # 1. Check for unusual noise patterns
        steps.append({
            "step": "noise_analysis",
            "action": "Analyzing noise patterns using Laplacian filter",
            "reasoning": "AI images often have unnaturally uniform or absent noise. Real photos have sensor noise."
        })
        
        noise_std = np.std(cv2.Laplacian(gray, cv2.CV_64F))
        
        if noise_std < 5:
            score += 0.15
            artifacts.append("unusually_low_noise")
            steps.append({
                "step": "noise_result",
                "action": f"⚠️ Very low noise detected (std={noise_std:.2f})",
                "impact": "+15% AI score",
                "reasoning": "Noise std < 5 is suspicious. Real photos have sensor noise (typically std > 10)."
            })
        elif noise_std > 50:
            score += 0.1
            artifacts.append("high_frequency_noise")
            steps.append({
                "step": "noise_result",
                "action": f"⚠️ Unusual high-frequency noise (std={noise_std:.2f})",
                "impact": "+10% AI score",
                "reasoning": "Very high noise can indicate AI upscaling artifacts."
            })
        else:
            steps.append({
                "step": "noise_result",
                "action": f"✓ Normal noise levels (std={noise_std:.2f})",
                "impact": "No change",
                "reasoning": "Noise pattern consistent with real photography."
            })
        
        # 2. Check for color banding
        steps.append({
            "step": "color_analysis",
            "action": "Analyzing color distribution and banding",
            "reasoning": "AI images may have limited color palettes or visible banding in gradients."
        })
        
        unique_colors = len(np.unique(img.reshape(-1, 3), axis=0))
        color_ratio = unique_colors / total_pixels
        
        if color_ratio < 0.1:
            score += 0.1
            artifacts.append("color_banding_detected")
            steps.append({
                "step": "color_result",
                "action": f"⚠️ Limited color palette ({unique_colors:,} unique colors, {color_ratio:.1%} ratio)",
                "impact": "+10% AI score",
                "reasoning": "Very few unique colors suggests posterization or AI generation."
            })
        else:
            steps.append({
                "step": "color_result",
                "action": f"✓ Rich color palette ({unique_colors:,} unique colors)",
                "impact": "No change",
                "reasoning": "Color diversity consistent with real photography."
            })
        
        # 3. Check saturation distribution
        steps.append({
            "step": "saturation_analysis",
            "action": "Analyzing saturation uniformity",
            "reasoning": "AI images often have unnaturally uniform saturation across the image."
        })
        
        saturation = hsv[:, :, 1]
        sat_std = np.std(saturation)
        
        if sat_std < 20:
            score += 0.1
            artifacts.append("uniform_saturation")
            steps.append({
                "step": "saturation_result",
                "action": f"⚠️ Very uniform saturation (std={sat_std:.2f})",
                "impact": "+10% AI score",
                "reasoning": "Real photos have varied saturation. AI images are often too consistent."
            })
        else:
            steps.append({
                "step": "saturation_result",
                "action": f"✓ Natural saturation variation (std={sat_std:.2f})",
                "impact": "No change",
                "reasoning": "Saturation variation consistent with real photography."
            })
        
        # 4. Check for repeating patterns (FFT analysis)
        steps.append({
            "step": "pattern_analysis",
            "action": "Running FFT analysis for repeating patterns",
            "reasoning": "Diffusion models can create subtle repeating textures detectable in frequency domain."
        })
        
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        threshold = np.mean(magnitude) + 3 * np.std(magnitude)
        peaks = np.sum(magnitude > threshold)
        
        if peaks > 100:
            score += 0.1
            artifacts.append("periodic_patterns_detected")
            steps.append({
                "step": "pattern_result",
                "action": f"⚠️ Detected {peaks} frequency peaks (suspicious periodic patterns)",
                "impact": "+10% AI score",
                "reasoning": "Many frequency peaks suggest repeating textures common in AI images."
            })
        else:
            steps.append({
                "step": "pattern_result",
                "action": f"✓ No suspicious periodic patterns ({peaks} peaks)",
                "impact": "No change",
                "reasoning": "Frequency analysis shows natural image structure."
            })
        
        # 5. Edge analysis
        steps.append({
            "step": "edge_analysis",
            "action": "Analyzing edge density and sharpness",
            "reasoning": "AI images can have unnaturally smooth areas or inconsistent edge sharpness."
        })
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / total_pixels
        
        if edge_density < 0.02:
            score += 0.1
            artifacts.append("low_edge_density")
            steps.append({
                "step": "edge_result",
                "action": f"⚠️ Very low edge density ({edge_density:.2%})",
                "impact": "+10% AI score",
                "reasoning": "Very smooth images with few edges can indicate AI over-smoothing."
            })
        else:
            steps.append({
                "step": "edge_result",
                "action": f"✓ Normal edge density ({edge_density:.2%})",
                "impact": "No change",
                "reasoning": "Edge structure consistent with real photography."
            })
        
        # 6. Check for JPEG artifacts vs. pristine image
        if image_path.suffix.lower() == '.png':
            steps.append({
                "step": "compression_analysis",
                "action": "Checking PNG for suspicious cleanliness",
                "reasoning": "AI-generated PNGs are often too clean compared to real photos."
            })
            
            block_std = []
            for i in range(0, gray.shape[0] - 8, 8):
                for j in range(0, gray.shape[1] - 8, 8):
                    block = gray[i:i+8, j:j+8]
                    block_std.append(np.std(block))
            avg_block_std = np.mean(block_std) if block_std else 0
            
            if avg_block_std < 10:
                score += 0.1
                artifacts.append("suspiciously_clean_image")
                steps.append({
                    "step": "compression_result",
                    "action": f"⚠️ Suspiciously clean PNG (block std={avg_block_std:.2f})",
                    "impact": "+10% AI score",
                    "reasoning": "Real photos have micro-variations. This is too uniform."
                })
            else:
                steps.append({
                    "step": "compression_result",
                    "action": f"✓ Normal image texture (block std={avg_block_std:.2f})",
                    "impact": "No change",
                    "reasoning": "Image has natural micro-variations."
                })
        
    except Exception as e:
        artifacts.append(f"analysis_error:{str(e)[:50]}")
        steps.append({
            "step": "error",
            "action": f"Analysis error: {str(e)[:50]}",
            "reasoning": "Some checks could not be completed."
        })
    
    return min(score, 1.0), artifacts, steps


def analyze_face_artifacts(image_path: Path) -> Tuple[float, List[str], List[Dict[str, Any]]]:
    """
    Analyze faces in image for AI generation artifacts.
    Returns (score, artifacts_found, steps).
    """
    artifacts = []
    score = 0.0
    steps = []
    
    steps.append({
        "step": "face_detection_start",
        "action": "Scanning image for faces using MediaPipe",
        "reasoning": "AI-generated faces often have subtle artifacts: too symmetric, smooth skin, eye anomalies."
    })
    
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        import mediapipe as mp
        
        img = cv2.imread(str(image_path))
        if img is None:
            return 0.0, [], steps
        
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if not FACE_DETECTOR_MODEL.exists():
            steps.append({
                "step": "face_model_missing",
                "action": f"⚠️ Face detector model not found",
                "impact": "Skipping face analysis",
                "reasoning": f"Model file missing at {FACE_DETECTOR_MODEL}. Run setup to download models."
            })
            return 0.0, [], steps
        
        base_options = python.BaseOptions(model_asset_path=str(FACE_DETECTOR_MODEL))
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=0.5
        )
        detector = vision.FaceDetector.create_from_options(options)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
        detection_result = detector.detect(mp_image)
        
        num_faces = len(detection_result.detections) if detection_result.detections else 0
        
        if num_faces == 0:
            steps.append({
                "step": "no_faces",
                "action": "No faces detected in image",
                "impact": "Skipping face analysis",
                "reasoning": "Face-specific checks not applicable to this image."
            })
            detector.close()
            return 0.0, [], steps
        
        steps.append({
            "step": "faces_found",
            "action": f"Detected {num_faces} face(s) - analyzing for AI artifacts",
            "reasoning": "Will check symmetry, skin texture, and facial proportions."
        })
        
        for i, detection in enumerate(detection_result.detections):
            bbox = detection.bounding_box
            x, y = max(0, bbox.origin_x), max(0, bbox.origin_y)
            w, h = bbox.width, bbox.height
            face_region = img[y:y+h, x:x+w]
            
            if face_region.size > 0:
                face_gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
                
                # Check for asymmetry
                steps.append({
                    "step": f"face_{i+1}_symmetry",
                    "action": f"Analyzing facial symmetry for face {i+1}",
                    "reasoning": "AI faces are often unnaturally symmetric. Real faces have slight asymmetry."
                })
                
                mid = face_gray.shape[1] // 2
                left_half = face_gray[:, :mid]
                right_half = cv2.flip(face_gray[:, mid:], 1)
                
                min_width = min(left_half.shape[1], right_half.shape[1])
                left_half = left_half[:, :min_width]
                right_half = right_half[:, :min_width]
                
                if left_half.shape == right_half.shape:
                    symmetry = np.mean(np.abs(left_half.astype(float) - right_half.astype(float)))
                    
                    if symmetry < 10:
                        score += 0.15
                        artifacts.append("face_too_symmetric")
                        steps.append({
                            "step": f"face_{i+1}_symmetry_result",
                            "action": f"⚠️ Face {i+1} is unusually symmetric (diff={symmetry:.2f})",
                            "impact": "+15% AI score",
                            "reasoning": "Symmetry < 10 is suspicious. Real faces have asymmetry > 15."
                        })
                    else:
                        steps.append({
                            "step": f"face_{i+1}_symmetry_result",
                            "action": f"✓ Face {i+1} has natural asymmetry (diff={symmetry:.2f})",
                            "impact": "No change",
                            "reasoning": "Normal facial asymmetry consistent with real person."
                        })
                
                # Check skin texture
                steps.append({
                    "step": f"face_{i+1}_skin",
                    "action": f"Analyzing skin texture for face {i+1}",
                    "reasoning": "AI often produces unnaturally smooth, poreless skin."
                })
                
                skin_std = np.std(face_gray)
                
                if skin_std < 15:
                    score += 0.1
                    artifacts.append("unnaturally_smooth_skin")
                    steps.append({
                        "step": f"face_{i+1}_skin_result",
                        "action": f"⚠️ Face {i+1} has unnaturally smooth skin (std={skin_std:.2f})",
                        "impact": "+10% AI score",
                        "reasoning": "Skin std < 15 suggests AI smoothing. Real skin has texture (std > 20)."
                    })
                else:
                    steps.append({
                        "step": f"face_{i+1}_skin_result",
                        "action": f"✓ Face {i+1} has natural skin texture (std={skin_std:.2f})",
                        "impact": "No change",
                        "reasoning": "Skin texture consistent with real photography."
                    })
        
        detector.close()
        
    except Exception as e:
        steps.append({
            "step": "face_analysis_error",
            "action": f"Face analysis unavailable: {str(e)[:50]}",
            "reasoning": "MediaPipe face detection not available. Skipping face checks."
        })
    
    return min(score, 1.0), artifacts, steps


def analyze_image(image_path: Path) -> Dict[str, Any]:
    """
    Full image analysis pipeline with detailed step-by-step reasoning.
    Returns comprehensive analysis results including thought process.
    """
    import time
    start_time = time.time()
    
    all_steps = []
    
    all_steps.append({
        "step": "start",
        "action": f"Starting AI detection analysis for: {image_path.name}",
        "reasoning": "Will perform 3-layer analysis: Metadata → Visual Artifacts → Face Analysis"
    })
    
    # Layer 1: Metadata Analysis (15% weight)
    all_steps.append({
        "step": "layer1_start",
        "action": "═══ LAYER 1: METADATA ANALYSIS (15% weight) ═══",
        "reasoning": "Fast check for obvious AI indicators in file metadata."
    })
    
    metadata, metadata_steps = extract_image_metadata(image_path)
    all_steps.extend(metadata_steps)
    
    metadata_score, metadata_flags, score_steps = analyze_metadata_score(metadata)
    all_steps.extend(score_steps)
    
    all_steps.append({
        "step": "layer1_complete",
        "action": f"Metadata layer complete: {metadata_score:.0%} AI probability",
        "reasoning": f"Found {len(metadata_flags)} suspicious indicators."
    })
    
    # Layer 2: Artifact Analysis (50% weight)
    all_steps.append({
        "step": "layer2_start",
        "action": "═══ LAYER 2: VISUAL ARTIFACT ANALYSIS (50% weight) ═══",
        "reasoning": "Deep pixel-level analysis for AI generation artifacts."
    })
    
    artifact_score, artifacts, artifact_steps = analyze_image_artifacts(image_path)
    all_steps.extend(artifact_steps)
    
    all_steps.append({
        "step": "layer2_complete",
        "action": f"Artifact layer complete: {artifact_score:.0%} AI probability",
        "reasoning": f"Found {len(artifacts)} visual anomalies."
    })
    
    # Layer 3: Face Analysis (35% weight)
    all_steps.append({
        "step": "layer3_start",
        "action": "═══ LAYER 3: FACE ANALYSIS (35% weight) ═══",
        "reasoning": "Specialized analysis for AI-generated faces if present."
    })
    
    face_score, face_artifacts, face_steps = analyze_face_artifacts(image_path)
    all_steps.extend(face_steps)
    
    all_steps.append({
        "step": "layer3_complete",
        "action": f"Face layer complete: {face_score:.0%} AI probability",
        "reasoning": f"Found {len(face_artifacts)} facial anomalies."
    })
    
    # Combine scores with weights
    if not face_artifacts or face_score == 0:
        # No face analysis, redistribute weight
        overall_score = 0.25 * metadata_score + 0.75 * artifact_score
        weight_note = "No faces detected - using metadata (25%) + artifacts (75%)"
    else:
        overall_score = (
            0.15 * metadata_score +
            0.50 * artifact_score +
            0.35 * face_score
        )
        weight_note = "Full analysis - metadata (15%) + artifacts (50%) + face (35%)"
    
    # Combine all artifacts
    all_artifacts = metadata_flags + artifacts + face_artifacts
    
    # Generate label
    if overall_score < 0.3:
        label = "Likely Authentic"
    elif overall_score < 0.6:
        label = "Uncertain"
    elif overall_score < 0.8:
        label = "Likely AI-Generated"
    else:
        label = "High Confidence AI"
    
    # Generate explanations
    explanations = []
    if metadata_flags:
        explanations.append(f"Metadata: {', '.join(metadata_flags)}")
    if artifacts:
        explanations.append(f"Visual artifacts: {', '.join(artifacts)}")
    if face_artifacts:
        explanations.append(f"Face analysis: {', '.join(face_artifacts)}")
    if not explanations:
        explanations.append("No significant AI indicators detected")
    
    processing_time = time.time() - start_time
    
    all_steps.append({
        "step": "final_calculation",
        "action": f"═══ FINAL RESULT: {overall_score:.0%} AI probability → {label} ═══",
        "reasoning": weight_note
    })
    
    return {
        "overall_score": round(overall_score, 3),
        "label": label,
        "layer_scores": {
            "metadata": round(metadata_score, 3),
            "artifacts": round(artifact_score, 3),
            "face_analysis": round(face_score, 3)
        },
        "detected_artifacts": all_artifacts,
        "explanations": explanations,
        "processing_time_seconds": round(processing_time, 2),
        "metadata": {
            "software": metadata.get("software"),
            "camera": f"{metadata.get('camera_make', '')} {metadata.get('camera_model', '')}".strip() or None,
            "has_gps": metadata.get("gps_data"),
            "creation_date": metadata.get("creation_date")
        },
        "analysis_steps": all_steps
    }
