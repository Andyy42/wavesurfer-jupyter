# WaveSurfer Jupyter

Interactive audio waveform and spectrogram visualization for Jupyter notebooks.

## Overview

WaveSurfer Jupyter provides an easy-to-use interface for visualizing audio files and arrays in Jupyter notebooks with synchronized waveform and spectrogram displays, powered by [WaveSurfer.js](https://wavesurfer.xyz/).

## Features

- **Interactive Waveforms**: Display audio with playback controls
- **Spectrograms**: Visualize frequency content over time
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

### RegionsPluginConfig


#### CTM file format

CTM format:

```
<utterance-id> <channel> <start-time> <duration> <word>
```
Where we do not differentiate between channels in current version. 
 
## Requirements

- Python >= 3.9
- IPython >= 7.0.0

### Optional Dependencies

For working with NumPy arrays:
- numpy >= 1.20.0
- soundfile >= 0.10.0

## License

MIT License - see LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- Built on [WaveSurfer.js](https://wavesurfer.xyz/)
- Inspired by the need for easy audio visualization in Jupyter notebooks
