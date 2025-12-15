"""Pytest configuration and shared fixtures."""

import tempfile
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
