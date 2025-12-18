"""Pytest configuration and shared fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def output_dir():
    """Fixture providing the output directory for test HTML files.

    Returns:
        Path: Path to the output directory.
    """
    output_path = Path(__file__).parent / "output"
    output_path.mkdir(exist_ok=True)
    return output_path


@pytest.fixture
def sample_audio_array():
    """Fixture providing a sample audio array for testing.

    Returns:
        np.ndarray: 1D numpy array with 1 second of sine wave audio at 16kHz.
    """
    sample_rate = 16000
    duration = 1.0
    frequency = 440.0  # A4 note

    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    audio = 0.5 * np.sin(2 * np.pi * frequency * t)

    return audio


@pytest.fixture
def sample_audio_file(tmp_path, sample_audio_array):
    """Fixture providing a temporary WAV file for testing.

    Args:
        tmp_path: pytest's built-in temporary directory fixture.
        sample_audio_array: Audio array from the sample_audio_array fixture.

    Returns:
        Path: Path to the temporary WAV file.
    """
    audio_path = tmp_path / "test_audio.wav"
    sf.write(audio_path, sample_audio_array, 16000)
    return audio_path


@pytest.fixture
def custom_spectrogram_config():
    """Fixture providing a custom spectrogram configuration.

    Returns:
        dict: Custom spectrogram configuration.
    """
    return {
        'height': 512,
        'frequency_max': 16000,
        'fft_samples': 2048,
        'color_map': 'gray',
        'scale': 'linear',
    }


@pytest.fixture
def custom_waveform_config():
    """Fixture providing a custom waveform configuration.

    Returns:
        dict: Custom waveform configuration.
    """
    return {
        'height': 200,
        'wave_color': 'rgb(0, 150, 255)',
        'progress_color': 'rgb(0, 100, 200)',
        'bar_width': 3,
    }


@pytest.fixture
def real_audio_file():
    """Fixture providing path to the real neutral.wav audio file.

    Returns:
        Path: Path to the neutral.wav file in tests/audios/.
    """
    audio_path = Path(__file__).parent / "audios" / "neutral.wav"
    if not audio_path.exists():
        pytest.skip(f"Real audio file not found: {audio_path}")
    return audio_path


@pytest.fixture
def sample_regions():
    """Sample regions for testing.

    Returns:
        List[RegionConfig]: List of sample regions.
    """
    from wavesurfer_jupyter import RegionConfig  # Local import to avoid circular dep
    return [
        RegionConfig(start=0.0, end=0.5, content="hello"),
        RegionConfig(start=0.5, end=1.0, content="world"),
        RegionConfig(start=1.0, end=1.5, content="test"),
    ]


@pytest.fixture
def sample_regions_with_colors():
    """Sample regions with custom colors.

    Returns:
        List[RegionConfig]: List of sample regions with colors.
    """
    from wavesurfer_jupyter import RegionConfig  # Local import to avoid circular dep
    return [
        RegionConfig(start=0.0, end=0.5, content="first", color="rgba(255, 0, 0, 0.3)"),
        RegionConfig(start=0.5, end=1.0, content="second", color="rgba(0, 255, 0, 0.3)"),
        RegionConfig(start=1.0, end=1.5, content="third", color="rgba(0, 0, 255, 0.3)"),
    ]


@pytest.fixture
def sample_ctm_file(tmp_path) -> Path:
    """Create a sample CTM file for testing."""
    ctm_path = tmp_path / "sample.ctm"
    content = """
# Sample CTM file for testing
file1 1 0.0 0.4 hello 0.95
file1 1 0.4 0.4 world 0.92
file1 1 0.8 0.4 testing 0.88
file2 1 0.0 0.5 different 0.90
"""
    ctm_path.write_text(content.strip())
    return ctm_path


@pytest.fixture
def sample_ctm_with_missing_fields(tmp_path) -> Path:
    """Create a CTM file with lines missing fields (should be skipped)."""
    ctm_path = tmp_path / "malformed.ctm"
    content = """
file1 1 0.0 0.4 hello 0.95
file1 1 0.4
file1 1 0.8 0.4 testing 0.88
"""
    ctm_path.write_text(content.strip())
    return ctm_path


@pytest.fixture
def sample_ctm_with_comments(tmp_path) -> Path:
    """Create a CTM file with comments and empty lines."""
    ctm_path = tmp_path / "comments.ctm"
    content = """
# This is a comment
file1 1 0.0 0.4 hello 0.95

; This is also a comment
file1 1 0.4 0.4 world 0.92

file1 1 0.8 0.4 testing 0.88
"""
    ctm_path.write_text(content.strip())
    return ctm_path


@pytest.fixture
def sample_json_simple_array(tmp_path) -> Path:
    """Create a simple JSON array file."""
    json_path = tmp_path / "simple.json"
    data = [
        {"start": 0.0, "end": 0.5, "text": "hello"},
        {"start": 0.5, "end": 1.0, "text": "world"},
        {"start": 1.0, "end": 1.5, "text": "testing"},
    ]
    json_path.write_text(json.dumps(data))
    return json_path


@pytest.fixture
def sample_json_segments_wrapper(tmp_path) -> Path:
    """Create a JSON with segments wrapper."""
    json_path = tmp_path / "segments.json"
    data = {
        "segments": [
            {"start": 0.0, "end": 0.5, "text": "hello"},
            {"start": 0.5, "end": 1.0, "text": "world"},
        ]
    }
    json_path.write_text(json.dumps(data))
    return json_path


@pytest.fixture
def sample_json_whisper_format(tmp_path) -> Path:
    """Create a Whisper-like JSON format."""
    json_path = tmp_path / "whisper.json"
    data = {
        "segments": [
            {"id_": 0, "seek": 0, "start": 0.0, "end": 0.5, "text": " hello", "tokens": [50364]},
            {"id_": 1, "seek": 0, "start": 0.5, "end": 1.0, "text": " world", "tokens": [1422]},
        ]
    }
    json_path.write_text(json.dumps(data))
    return json_path


@pytest.fixture
def sample_json_custom_keys(tmp_path) -> Path:
    """Create a JSON with custom key names."""
    json_path = tmp_path / "custom.json"
    data = [
        {"begin": 0.0, "finish": 0.5, "word": "hello"},
        {"begin": 0.5, "finish": 1.0, "word": "world"},
    ]
    json_path.write_text(json.dumps(data))
    return json_path


@pytest.fixture
def sample_custom_plot():
    """Fixture providing a sample custom plot config.

    Returns:
        CustomPlotConfig: Sample plot configuration.
    """
    from wavesurfer_jupyter import CustomPlotConfig  # Local import to avoid circular dep

    times = np.linspace(0, 1.0, 100)
    values = 200 + 50 * np.sin(2 * np.pi * 2 * times)

    return CustomPlotConfig(
        times=times,
        values=values,
        label="Test Plot",
        line_color='rgb(0, 100, 200)',
    )
