"""WaveSurfer Jupyter - Interactive audio visualization for Jupyter notebooks.

This package provides tools to visualize audio waveforms and spectrograms
in Jupyter notebooks using WaveSurfer.js, with support for time-aligned
regions and transcript annotations.

## Architecture Overview

The package is organized into focused modules:

- **config.py**: Dataclass configurations for all visualization components
- **validators.py**: Centralized validation logic for data integrity
- **parsers.py**: CTM and JSON transcript format parsers
- **region_utils.py**: Region format normalization utilities
- **js_components.py**: JavaScript component builders for WaveSurfer plugins
- **wavesurfer_wrapper.py**: Main AudioVisualizer class and convenience functions

## Design Principles

1. **Separation of Concerns**: Each module has a single, well-defined responsibility
2. **Validation First**: All inputs are validated using centralized validators
3. **Component-Based JS Generation**: JavaScript code is built using focused component builders
4. **Flexible Configuration**: Supports both dataclass and dictionary inputs

## Data Flow

1. User provides audio file/array + optional configurations
2. Configurations are normalized via `_init_config()`
3. Audio data is base64-encoded
4. JavaScript components are built using js_components module
5. HTML template is assembled and returned as IPython.display.HTML object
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
