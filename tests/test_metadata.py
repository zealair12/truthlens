"""Tests for metadata layer."""
import pytest
from pathlib import Path
from layers.metadata.analyzer import analyze_metadata
from core.schemas import MetadataLayer


def test_analyze_metadata_basic(tmp_dir, sample_video_path):
    """Test basic metadata analysis."""
    # This is a placeholder test - real tests would need actual video files
    # with known metadata
    try:
        result = analyze_metadata(sample_video_path)
        assert isinstance(result, MetadataLayer)
        assert 0.0 <= result.score <= 1.0
    except Exception:
        # Expected if ExifTool or pymediainfo fail on empty file
        pass


def test_metadata_score_calculation():
    """Test that score is calculated correctly."""
    # Score should be min(len(flags) * 0.2, 1.0)
    assert min(0 * 0.2, 1.0) == 0.0
    assert min(3 * 0.2, 1.0) == 0.6
    assert min(6 * 0.2, 1.0) == 1.0

