"""Configuration dataclasses for WaveSurfer visualization."""

from dataclasses import dataclass, asdict
from typing import Dict, Literal, Optional


@dataclass
class SpectrogramConfig:
    """Configuration for spectrogram visualization.

    Args:
        labels (bool): Display frequency labels on the left side. Default: True.
        height (int): Height of the spectrogram in pixels. Default: 256.
        split_channels (bool): Render separate spectrograms for each audio channel. Default: False.
        scale (str): Frequency scale type ('mel', 'linear', 'logarithmic', 'bark', 'erb'). Default: 'mel'.
        frequency_max (int): Maximum frequency to display in Hz. Default: 8000.
        frequency_min (int): Minimum frequency to display in Hz. Default: 0.
        fft_samples (int): Number of samples for FFT (512, 1024, 2048, 4096, 8192). Default: 1024.
        noverlap (int, optional): Overlap between FFT windows. Default: 512.
        window_func (str): FFT window function type. Default: 'hann'.
        labels_background (str): Background color for frequency labels (CSS color). Default: 'rgba(0, 0, 0, 0.1)'.
        labels_color (str, optional): Text color for frequency labels (CSS color). Default: None.
        use_web_worker (bool): Use web worker for FFT calculations. Default: True.
        color_map (str): Color scheme for frequency intensity ('gray', 'igray', 'roseus'). Default: 'roseus'.
        gain_db (int): Brightness adjustment in decibels (-20 to +40). Default: 20.
        range_db (int): Dynamic range in decibels (20 to 120). Default: 80.
        max_canvas_width (int): Maximum canvas width before splitting. Default: 30000.

    Note:
        See WaveSurfer.js Spectrogram plugin documentation for details:
        https://wavesurfer.xyz/docs/types/plugins_spectrogram.SpectrogramPluginOptions
    """

    labels: bool = True
    height: int = 256
    split_channels: bool = False
    scale: Literal['mel', 'linear', 'logarithmic', 'bark', 'erb'] = 'mel'
    frequency_max: int = 8000
    frequency_min: int = 0
    fft_samples: Literal[512, 1024, 2048, 4096, 8192] = 1024
    noverlap: Optional[int] = 512
    window_func: Literal[
        'hann', 'hamming', 'blackman', 'bartlett',
        'cosine', 'gauss', 'lanczos', 'rectangular', 'triangular'
    ] = 'hann'
    labels_background: str = 'rgba(0, 0, 0, 0.1)'
    labels_color: Optional[str] = None
    use_web_worker: bool = True
    color_map: Literal['gray', 'igray', 'roseus'] = 'roseus'
    gain_db: int = 20
    range_db: int = 80
    max_canvas_width: int = 30000

    def to_js_dict(self) -> Dict:
        """Convert to JavaScript-friendly dictionary with camelCase keys.

        Returns:
            dict: Configuration dictionary with camelCase keys for JavaScript.
        """
        config_dict = {}
        for key, value in asdict(self).items():
            # Convert snake_case to camelCase for JavaScript
            js_key = ''.join(
                word.capitalize() if i > 0 else word
                for i, word in enumerate(key.split('_'))
            )
            config_dict[js_key] = value

        return config_dict


@dataclass
class WaveformConfig:
    """Configuration for WaveSurfer waveform display.

    Args:
        height (int): Height of the waveform in pixels. Default: 128.
        wave_color (str): Color of the waveform (CSS color). Default: 'rgb(200, 0, 200)'.
        progress_color (str): Color of the progress indicator (CSS color). Default: 'rgb(100, 0, 100)'.
        bar_width (int): Width of waveform bars in pixels. Default: 2.
        bar_gap (int): Gap between waveform bars in pixels. Default: 1.
        bar_radius (int): Border radius of waveform bars in pixels. Default: 2.
        min_px_per_sec (int): Minimum pixels per second for scrollable audio. Default: 50.
        responsive (bool): Make waveform responsive to container width. Default: True.
        normalize (bool): Normalize waveform amplitude. Default: True.

    Note:
        See WaveSurfer.js Spectrogram plugin documentation for details:
        https://wavesurfer.xyz/docs/types/wavesurfer.WaveSurferOptions
    """

    height: int = 128
    wave_color: str = 'rgb(200, 0, 200)'
    progress_color: str = 'rgb(100, 0, 100)'
    bar_width: int = 2
    bar_gap: int = 1
    bar_radius: int = 2
    min_px_per_sec: int = 50
    responsive: bool = True
    normalize: bool = True

    def to_js_dict(self) -> Dict:
        """Convert dataclass to JavaScript object notation.

        Returns:
            dict: Configuration dictionary with camelCase keys for JavaScript.
        """
        config_dict = {}
        for key, value in asdict(self).items():
            # Convert snake_case to camelCase for JavaScript
            js_key = ''.join(
                word.capitalize() if i > 0 else word
                for i, word in enumerate(key.split('_'))
            )
            config_dict[js_key] = value

        return config_dict
