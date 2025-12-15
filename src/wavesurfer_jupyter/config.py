"""Configuration dataclasses for WaveSurfer visualization."""

from dataclasses import dataclass, asdict
from typing import Dict, List, Literal, Optional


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
        scrollable (bool): Enable scrollable audio mode for long waveforms. When enabled,
            the waveform can be navigated via horizontal scrolling and zooming. Default: False.
        auto_scroll (bool): Automatically scroll to keep playback position visible.
            Only applies when scrollable=True. Default: True.
        zoom_level (int): Initial zoom level in pixels per second. Higher values = more zoomed in.
            Only applies when scrollable=True. If None, uses min_px_per_sec. Default: None.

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
    scrollable: bool = False
    auto_scroll: bool = True
    zoom_level: Optional[int] = None

    def to_js_dict(self) -> Dict:
        """Convert dataclass to JavaScript object notation.

        Returns:
            dict: Configuration dictionary with camelCase keys for JavaScript.
        """
        config_dict = {}
        for key, value in asdict(self).items():
            # Skip scrollable-specific config that's handled separately
            if key in ('scrollable', 'zoom_level'):
                continue
            
            # Convert snake_case to camelCase for JavaScript
            js_key = ''.join(
                word.capitalize() if i > 0 else word
                for i, word in enumerate(key.split('_'))
            )
            config_dict[js_key] = value

        return config_dict


@dataclass
class TimelineConfig:
    """Configuration for WaveSurfer Timeline plugin.

    The Timeline plugin displays a chronological timeline below the waveform,
    providing visual time markers for navigation.

    Args:
        height (int): Height of the timeline in pixels. Default: 20.
        time_interval (float): Interval between ticks in seconds. Default: 1.
        primary_label_interval (float): Interval between primary (major) numeric labels in seconds. Default: 5.
        secondary_label_interval (float): Interval between secondary (minor) numeric labels in seconds. Default: 1.
        primary_color (str): Color for primary (major) time markers. Default: 'rgba(0, 0, 0, 0.5)'.
        secondary_color (str): Color for secondary (minor) time markers. Default: 'rgba(0, 0, 0, 0.25)'.
        primary_font_color (str): Font color for primary time labels. Default: 'rgba(0, 0, 0, 0.8)'.
        secondary_font_color (str): Font color for secondary time labels. Default: 'rgba(0, 0, 0, 0.6)'.
        font_family (str): Font family for time labels. Default: 'Arial'.
        font_size (str): Font size for time labels. Default: '10px'.
        notch_percent_height (int): Height of minor notches as percentage of timeline height.
            Major ticks are always 100% height. Default: 50.

    Note:
        See WaveSurfer.js Timeline plugin documentation for details:
        https://wavesurfer.xyz/docs/types/plugins_timeline.TimelinePluginOptions
    """

    height: int = 20
    time_interval: float = 1
    primary_label_interval: float = 5
    secondary_label_interval: float = 1
    primary_color: str = 'rgba(0, 0, 0, 0.5)'
    secondary_color: str = 'rgba(0, 0, 0, 0.25)'
    primary_font_color: str = 'rgba(0, 0, 0, 0.8)'
    secondary_font_color: str = 'rgba(0, 0, 0, 0.6)'
    font_family: str = 'Arial'
    font_size: str = '10px'
    notch_percent_height: int = 50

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
class HoverConfig:
    """Configuration for WaveSurfer Hover plugin.

    The Hover plugin displays a tooltip with the current time when hovering over the waveform.

    Args:
        label_background (str): Background color of the hover label. Default: '#555'.
        label_color (str): Color of the label text. Default: '#fff'.
        label_size (int): Font size of the label text in pixels. Default: 11.
        line_color (str): Color of the hover cursor line. Default: '#00f'.
        line_width (int): Width of the hover cursor line in pixels. Default: 1.

    Note:
        See WaveSurfer.js Hover plugin documentation for details:
        https://wavesurfer.xyz/docs/types/plugins_hover.HoverPluginOptions
    """

    label_background: str = '#555'
    label_color: str = '#fff'
    label_size: int = 11
    line_color: str = '#00f'
    line_width: int = 1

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
class RegionConfig:
    """Configuration for a single region annotation.

    Regions represent time-based annotations on the audio waveform, such as words,
    segments, or other time-aligned data.

    Args:
        start (float): Start time of the region in seconds.
        end (float): End time of the region in seconds.
        content (str, optional): Text content/label for the region (e.g., word, transcript).
            Will be HTML-escaped for security. Default: None.
        color (str, optional): Background color for the region (CSS color).
            If None, a color will be auto-assigned from the default palette. Default: None.
        drag (bool): Whether the region can be dragged. Default: False.
        resize (bool): Whether the region can be resized. Default: False.
        channel_idx (int, optional): Audio channel index for multi-channel audio.
            If None, region spans all channels. Default: None.
        id_ (str, optional): Unique identifier for the region. If None, one will be auto-generated.
            Default: None.
        text_color (str, optional): Color for the region text label (CSS color).
            Default: 'white'.
        font_size (str, optional): Font size for the region text (CSS size, e.g., '12px', '1em').
            Default: None (uses WaveSurfer.js default).
        font_family (str, optional): Font family for the region text (CSS font-family).
            Default: None (uses WaveSurfer.js default).

    Note:
        See WaveSurfer.js Regions plugin documentation for details:
        https://wavesurfer.xyz/docs/types/plugins_regions.RegionParams
    """

    start: float
    end: float
    content: Optional[str] = None
    color: Optional[str] = None
    drag: bool = False
    resize: bool = False
    channel_idx: Optional[int] = None
    id_: Optional[str] = None
    text_color: str = 'white'
    font_size: Optional[str] = None
    font_family: Optional[str] = None

    def to_js_dict(self) -> Dict:
        """Convert to JavaScript-friendly dictionary with camelCase keys.

        Returns:
            dict: Configuration dictionary with camelCase keys for JavaScript.
                None values are excluded from the output.
        """
        config_dict = {}
        for key, value in asdict(self).items():
            # Skip None values - let WaveSurfer.js use its defaults
            if value is None:
                continue

            # Convert snake_case to camelCase for JavaScript
            if key == 'channel_idx':
                js_key = 'channelIdx'
            else:
                js_key = ''.join(
                    word.capitalize() if i > 0 else word
                    for i, word in enumerate(key.split('_'))
                )
            config_dict[js_key] = value

        return config_dict


@dataclass
class RegionsPluginConfig:
    """Configuration for the WaveSurfer.js Regions plugin.

    Args:
        regions (List[RegionConfig], optional): List of regions to display.
            Default: None (empty list).
        min_length (float, optional): Minimum length of a region in seconds. Default: None.
        max_length (float, optional): Maximum length of a region in seconds. Default: None.
        drag_selection (bool): Enable creating regions by dragging on the waveform.
            Default: False.
        enable_region_replay (bool): Add a checkbox to each region to enable replay of that region.
            When enabled, clicking a region will play only that region's audio. Default: True.

    Note:
        See WaveSurfer.js Regions plugin documentation for details:
        https://wavesurfer.xyz/docs/types/plugins_regions.RegionsPluginOptions
    """

    regions: Optional[List[RegionConfig]] = None
    min_length: Optional[float] = None
    max_length: Optional[float] = None
    drag_selection: bool = False
    enable_region_replay: bool = True

    def to_js_dict(self) -> Dict:
        """Convert to JavaScript-friendly dictionary with camelCase keys.

        Returns:
            dict: Configuration dictionary with camelCase keys for JavaScript.
                Regions are converted to their dictionary representation.
                None values and False booleans are excluded.
        """
        config_dict = {}
        for key, value in asdict(self).items():
            # Skip None values and False booleans (use WaveSurfer.js defaults)
            if value is None or value is False:
                continue

            # Convert snake_case to camelCase for JavaScript
            js_key = ''.join(
                word.capitalize() if i > 0 else word
                for i, word in enumerate(key.split('_'))
            )

            # Don't include regions in the plugin config - they're added separately
            if key == 'regions':
                continue

            config_dict[js_key] = value

        return config_dict
