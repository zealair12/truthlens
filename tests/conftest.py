"""Pytest configuration and fixtures."""
import pytest
from pathlib import Path
import tempfile
import shutil


@pytest.fixture
def tmp_dir():
    """Create temporary directory for tests."""
    tmp = tempfile.mkdtemp()
    yield Path(tmp)
    shutil.rmtree(tmp)


@pytest.fixture
def sample_video_path(tmp_dir):
    """Create a dummy video file for testing."""
    video_path = tmp_dir / "test_video.mp4"
    # Create empty file (actual video would be needed for real tests)
    video_path.touch()
    return video_path

