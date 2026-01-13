"""Pydantic models for data contracts."""
from pydantic import BaseModel, Field, HttpUrl
from typing import Optional, List, Dict, Literal, Any
from enum import Enum


class VideoInput(BaseModel):
    """Input to POST /analyze/video"""
    url: Optional[HttpUrl] = None
    file_name: Optional[str] = None  # For uploaded files
    task_id: Optional[str] = None  # Will be generated if not provided


class ImageInput(BaseModel):
    """Input to POST /analyze/image"""
    url: Optional[HttpUrl] = None
    file_name: Optional[str] = None
    task_id: Optional[str] = None


class AudioInput(BaseModel):
    """Input to POST /analyze/audio"""
    url: Optional[HttpUrl] = None
    file_name: Optional[str] = None
    task_id: Optional[str] = None


class MetadataLayer(BaseModel):
    """Layer 1 output - Metadata analysis"""
    score: float = Field(..., ge=0.0, le=1.0, description="Metadata-based deepfake score")
    flags: List[str] = Field(default_factory=list, description="Detected flags")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata details")


class NeuralLayer(BaseModel):
    """Layer 2 output - Neural network analysis"""
    visual_score: float = Field(..., ge=0.0, le=1.0, description="Visual deepfake score")
    audio_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Audio deepfake score")
    fusion_score: float = Field(..., ge=0.0, le=1.0, description="Combined visual+audio score")
    face_detected: bool = Field(..., description="Whether faces were detected")
    frame_count: int = Field(..., description="Number of frames analyzed")
    audio_detected: bool = Field(..., description="Whether audio was detected")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional neural layer details")


class BehavioralLayer(BaseModel):
    """Layer 3 output - Behavioral/temporal analysis"""
    blink_rate: float = Field(..., description="Blinks per minute")
    lip_sync_corr: Optional[float] = Field(None, ge=0.0, le=1.0, description="Lip-sync correlation coefficient")
    score: float = Field(..., ge=0.0, le=1.0, description="Behavioral deepfake score")
    flags: List[str] = Field(default_factory=list, description="Detected behavioral flags")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional behavioral details")


class FinalOutput(BaseModel):
    """Final result returned to extension"""
    overall_score: float = Field(..., ge=0.0, le=1.0, description="Overall deepfake probability")
    label: Literal["Likely Authentic", "Uncertain", "Likely AI-Generated", "High Confidence AI"] = Field(
        ..., description="Human-readable label"
    )
    layer_scores: Dict[str, float] = Field(..., description="Individual layer scores")
    conditions: List[str] = Field(default_factory=list, description="Processing conditions (e.g., no_audio)")
    explanations: List[str] = Field(default_factory=list, description="Human-readable explanations")
    task_id: str = Field(..., description="Task identifier")
    processing_time_seconds: float = Field(..., description="Total processing time")


class ImageOutput(BaseModel):
    """Result for image analysis"""
    overall_score: float = Field(..., ge=0.0, le=1.0, description="AI-generation probability")
    label: Literal["Likely Authentic", "Uncertain", "Likely AI-Generated", "High Confidence AI"] = Field(
        ..., description="Human-readable label"
    )
    layer_scores: Dict[str, float] = Field(..., description="Individual analysis scores")
    detected_artifacts: List[str] = Field(default_factory=list, description="Detected AI artifacts")
    explanations: List[str] = Field(default_factory=list, description="Human-readable explanations")
    task_id: str = Field(..., description="Task identifier")
    processing_time_seconds: float = Field(..., description="Total processing time")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Extracted metadata")


class AudioOutput(BaseModel):
    """Result for audio analysis"""
    overall_score: float = Field(..., ge=0.0, le=1.0, description="AI-generation probability")
    label: Literal["Likely Authentic", "Uncertain", "Likely AI-Generated", "High Confidence AI"] = Field(
        ..., description="Human-readable label"
    )
    layer_scores: Dict[str, float] = Field(..., description="Individual analysis scores")
    detected_artifacts: List[str] = Field(default_factory=list, description="Detected synthetic speech artifacts")
    explanations: List[str] = Field(default_factory=list, description="Human-readable explanations")
    task_id: str = Field(..., description="Task identifier")
    processing_time_seconds: float = Field(..., description="Total processing time")
    voice_characteristics: Dict[str, Any] = Field(default_factory=dict, description="Voice analysis details")

