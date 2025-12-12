"""WaveSurfer Jupyter - Interactive audio visualization for Jupyter notebooks.

This package provides tools to visualize audio waveforms and spectrograms
in Jupyter notebooks using WaveSurfer.js.
"""

from wavesurfer_jupyter.config import SpectrogramConfig, WaveformConfig
from wavesurfer_jupyter.wavesurfer_wrapper import (
    AudioVisualizer,
    display_audio_array,
    display_audio_file,
)

__version__ = "0.1.0"

__all__ = [
    "AudioVisualizer",
    "SpectrogramConfig",
    "WaveformConfig",
    "display_audio_array",
    "display_audio_file",
]
