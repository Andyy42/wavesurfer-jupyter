"""WaveSurfer Jupyter - Interactive audio visualization for Jupyter notebooks.

This package provides tools to visualize audio waveforms and spectrograms
in Jupyter notebooks using WaveSurfer.js, with support for time-aligned
regions and transcript annotations.
"""

from wavesurfer_jupyter.config import (
    CustomPlotConfig,
    CustomPlotsConfig,
    HoverConfig,
    RegionConfig,
    RegionsPluginConfig,
    SpectrogramConfig,
    TimelineConfig,
    WaveformConfig,
)
from wavesurfer_jupyter.parsers import parse_ctm, parse_json_transcript
from wavesurfer_jupyter.region_utils import (
    SimpleRegion,
    normalize_regions,
    regions_from_preloaded_data,
)
from wavesurfer_jupyter.wavesurfer_wrapper import (
    AudioVisualizer,
    display_audio_array,
    display_audio_file,
    display_audio_with_ctm,
    display_audio_with_json,
)

__version__ = "0.1.0"

__all__ = [
    # Core visualizer
    "AudioVisualizer",
    # Configuration classes
    "CustomPlotConfig",
    "CustomPlotsConfig",
    "HoverConfig",
    "RegionConfig",
    "RegionsPluginConfig",
    "SimpleRegion",
    "SpectrogramConfig",
    "TimelineConfig",
    "WaveformConfig",
    # Basic display functions
    "display_audio_array",
    "display_audio_file",
    # Transcript integration functions
    "display_audio_with_ctm",
    "display_audio_with_json",
    # Parser functions
    "parse_ctm",
    "parse_json_transcript",
    # Region utilities
    "normalize_regions",
    "regions_from_preloaded_data",
]
