# WaveSurfer Jupyter

Interactive audio waveform and spectrogram visualization for Jupyter notebooks.

## Overview

WaveSurfer Jupyter provides an easy-to-use interface for visualizing audio files and arrays in Jupyter notebooks with synchronized waveform and spectrogram displays, powered by [WaveSurfer.js](https://wavesurfer.xyz/).

## Features

- **Interactive Waveforms**: Display audio with playback controls
- **Spectrograms**: Visualize frequency content over time
- **Custom Plot Overlays**: Overlay time-series data (pitch, energy, features) above waveform
- **Regions Support**: Annotate and visualize time-based regions (words, segments, etc.)
- **Scrollable Waveforms**: Navigate long audio files with zoom and scroll
- **Timeline Plugin**: Display time markers for easy navigation
- **Multiple Formats**: Support for WAV, MP3, OGG, FLAC, and M4A
- **NumPy Integration**: Visualize audio arrays directly
- **Customizable**: Full control over waveform and spectrogram appearance
- **Zero Backend**: Uses WaveSurfer.js CDN, no server setup required

## Installation

### Basic Installation

```bash
pip install wavesurfer-jupyter
```

### With Audio Processing Support

To use the `display_from_array` method with NumPy arrays:

```bash
pip install wavesurfer-jupyter[audio]
```

## Quick Start

### Display an Audio File

```python
from wavesurfer_jupyter import display_audio_file

display_audio_file('audio.wav')
```

### Display a NumPy Array

```python
import numpy as np
from wavesurfer_jupyter import display_audio_array

# Generate 1 second of audio at 16kHz
audio = np.random.randn(16000)
display_audio_array(audio, sample_rate=16000)
```

## Usage

### Basic Usage

```python
from wavesurfer_jupyter import AudioVisualizer

viz = AudioVisualizer()
viz.display_from_file('audio.wav')
```

### Custom Configuration

```python
from wavesurfer_jupyter import AudioVisualizer, SpectrogramConfig, WaveformConfig

# Configure spectrogram
spec_config = SpectrogramConfig(
    height=512,
    frequency_max=16000,
    fft_samples=2048,
    color_map='roseus'
)

# Configure waveform
wave_config = WaveformConfig(
    height=200,
    wave_color='rgb(0, 150, 255)',
    progress_color='rgb(0, 100, 200)'
)

viz = AudioVisualizer(
    spectrogram_config=spec_config,
    waveform_config=wave_config
)
viz.display_from_file('audio.wav')
```

### Using Dictionaries for Configuration

```python
from wavesurfer_jupyter import AudioVisualizer

viz = AudioVisualizer(
    spectrogram_config={'height': 512, 'frequency_max': 16000},
    waveform_config={'wave_color': 'rgb(0, 150, 255)'}
)
viz.display_from_file('audio.wav')
```

### Regions and Annotations

Display time-aligned annotations such as transcripts or segments:

```python
from wavesurfer_jupyter import AudioVisualizer, RegionConfig

# Define regions
regions = [
    RegionConfig(start=0.5, end=1.2, content="hello", color="rgba(100, 149, 237, 0.3)"),
    RegionConfig(start=1.5, end=2.0, content="world", color="rgba(147, 112, 219, 0.3)"),
]

viz = AudioVisualizer(regions_config=regions)
viz.display_from_file('audio.wav')
```

### Working with CTM Files (Speech Recognition)

Parse and display CTM (Conversation Time Mark) format transcripts:

```python
from wavesurfer_jupyter import display_audio_with_ctm

# Display audio with CTM transcript
display_audio_with_ctm('audio.wav', 'transcript.ctm')
```

CTM format:
```
<utterance-id> <channel> <start-time> <duration> <word> [confidence]
```

### Working with JSON Transcripts

Parse and display JSON format transcripts:

```python
from wavesurfer_jupyter import display_audio_with_json

# Display audio with JSON transcript
display_audio_with_json('audio.wav', 'transcript.json')
```

Supported JSON formats:
- Simple array: `[{"start": 0.5, "end": 1.2, "text": "word"}, ...]`
- Whisper format: `{"segments": [{"start": ..., "end": ..., "text": ...}]}`
- Custom key names (configurable)

### Scrollable Waveforms

Enable scrolling and zooming for long audio files:

```python
from wavesurfer_jupyter import AudioVisualizer, WaveformConfig

wave_config = WaveformConfig(
    scrollable=True,
    min_px_per_sec=50,
    zoom_level=100  # Initial zoom level
)

viz = AudioVisualizer(waveform_config=wave_config)
viz.display_from_file('long_audio.wav')
```

### Custom Plot Overlays

Overlay time-series numerical data (pitch, energy, or other features) above the waveform:

```python
import numpy as np
from wavesurfer_jupyter import AudioVisualizer, CustomPlotConfig

# Create sample data
times = np.linspace(0, 2.0, 100)
pitch = 200 + 50 * np.sin(2 * np.pi * times)

# Configure plot
plot = CustomPlotConfig(
    times=times,
    values=pitch,
    label="Pitch (Hz)",
    line_color='rgb(0, 100, 200)',
    fill_color='rgba(0, 100, 200, 0.2)',
    height=100,
)

# Display with overlay
viz = AudioVisualizer(custom_plots_config=[plot])
viz.display_from_array(audio, sample_rate=16000)
```

You can overlay multiple plots by providing a list:

```python
plots = [
    CustomPlotConfig(times=times, values=pitch, label="Pitch (Hz)"),
    CustomPlotConfig(times=times, values=energy, label="Energy", normalize=True),
]
viz = AudioVisualizer(custom_plots_config=plots)
```

## Configuration Options

### SpectrogramConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `labels` | bool | True | Display frequency labels |
| `height` | int | 256 | Height in pixels |
| `scale` | str | 'mel' | Frequency scale ('mel', 'linear', 'logarithmic', 'bark', 'erb') |
| `frequency_max` | int | 8000 | Maximum frequency in Hz |
| `frequency_min` | int | 0 | Minimum frequency in Hz |
| `fft_samples` | int | 1024 | FFT sample count (512, 1024, 2048, 4096, 8192) |
| `color_map` | str | 'roseus' | Color scheme ('gray', 'igray', 'roseus') |
| `window_func` | str | 'hann' | Window function type |

### WaveformConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `height` | int | 128 | Height in pixels |
| `wave_color` | str | 'rgb(200, 0, 200)' | Waveform color |
| `progress_color` | str | 'rgb(100, 0, 100)' | Progress indicator color |
| `bar_width` | int | 2 | Bar width in pixels |
| `bar_gap` | int | 1 | Gap between bars in pixels |
| `normalize` | bool | True | Normalize waveform amplitude |
| `responsive` | bool | True | Responsive to container width |
| `scrollable` | bool | False | Enable scrollable mode for long audio |
| `min_px_per_sec` | int | 50 | Minimum pixels per second (scrollable mode) |
| `zoom_level` | int | None | Initial zoom level (scrollable mode) |

### RegionConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `start` | float | Required | Start time in seconds |
| `end` | float | Required | End time in seconds |
| `content` | str | None | Text label for the region |
| `color` | str | None | Background color (auto-assigned if None) |
| `drag` | bool | False | Allow dragging the region |
| `resize` | bool | False | Allow resizing the region |
| `id_` | str | None | Unique identifier (auto-generated if None) |

### RegionsPluginConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `regions` | list | None | List of RegionConfig objects |
| `min_length` | float | None | Minimum region length in seconds |
| `max_length` | float | None | Maximum region length in seconds |
| `drag_selection` | bool | False | Enable creating regions by dragging |
| `enable_region_replay` | bool | True | Add replay controls for regions |

### TimelineConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `height` | int | 20 | Height in pixels |
| `time_interval` | float | 1 | Interval between ticks in seconds |
| `primary_label_interval` | float | 5 | Interval for major labels in seconds |
| `secondary_label_interval` | float | 1 | Interval for minor labels in seconds |

### HoverConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `label_background` | str | '#555' | Background color of hover label |
| `label_color` | str | '#fff' | Text color of hover label |
| `line_color` | str | '#00f' | Color of hover cursor line |
| `line_width` | int | 1 | Width of hover cursor line |

### CustomPlotConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `times` | np.ndarray | Required | 1D array of time points in seconds |
| `values` | np.ndarray | Required | 1D array of values (same length as times) |
| `height` | int | 80 | Height of plot in pixels |
| `label` | str | None | Label displayed on the plot |
| `line_color` | str | 'rgb(50, 150, 250)' | Color of the plot line |
| `line_width` | int | 2 | Width of the plot line in pixels |
| `fill_color` | str | 'rgba(50, 150, 250, 0.2)' | Fill color under the line |
| `background_color` | str | 'rgba(255, 255, 255, 0.8)' | Background color of plot |
| `show_grid` | bool | True | Show horizontal grid lines |
| `grid_color` | str | 'rgba(0, 0, 0, 0.1)' | Color of grid lines |
| `show_y_axis` | bool | True | Show Y-axis values |
| `y_axis_label_color` | str | 'rgba(0, 0, 0, 0.7)' | Color of Y-axis labels |
| `y_min` | float | None | Minimum Y-axis value (auto-scales if None) |
| `y_max` | float | None | Maximum Y-axis value (auto-scales if None) |
| `normalize` | bool | False | Normalize values to [0, 1] |

### CustomPlotsConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `plots` | list | Required | List of CustomPlotConfig objects |
| `spacing` | int | 5 | Vertical spacing between plots in pixels |

## API Reference

### Convenience Functions

- `display_audio_file(path, **configs)` - Quick display of audio file
- `display_audio_array(array, sample_rate, **configs)` - Quick display of audio array
- `display_audio_with_ctm(audio_path, ctm_path, **kwargs)` - Display with CTM transcript
- `display_audio_with_json(audio_path, json_path, **kwargs)` - Display with JSON transcript

### Region Utilities

- `normalize_regions(regions, validate=True)` - Convert various region formats to RegionConfig
- `regions_from_preloaded_data(data)` - Create regions from preloaded CTM/JSON data
- `parse_ctm(ctm_path, file_id=None, confidence_threshold=0.0)` - Parse CTM file
- `parse_json_transcript(json_path, **key_mappings)` - Parse JSON transcript

## Requirements

- Python >= 3.9
- IPython >= 7.0.0

### Optional Dependencies

For working with NumPy arrays:
- numpy >= 1.20.0
- soundfile >= 0.10.0

## Development

### Code Quality

The codebase follows strict code quality standards:
- **Type Safety**: Full type annotations with pyright validation
- **Linting**: Clean code verified with ruff
- **Testing**: Comprehensive test suite with pytest
- **Code Style**: Modern Python practices (Python 3.9+)

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Built on [WaveSurfer.js](https://wavesurfer.xyz/)
- Inspired by the need for easy audio visualization in Jupyter notebooks
