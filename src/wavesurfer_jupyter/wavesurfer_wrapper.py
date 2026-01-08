"""Interactive audio waveform and spectrogram visualization for Jupyter notebooks.

This module provides functionality to display interactive audio waveforms with spectrograms
in Jupyter notebooks using WaveSurfer.js (https://wavesurfer.xyz/).

Example::

    from wavesurfer_jupyter import AudioVisualizer

    viz = AudioVisualizer()
    viz.display_from_file('audio.wav')

Example::

    from wavesurfer_jupyter import SpectrogramConfig, WaveformConfig

    spec_config = SpectrogramConfig(height=512, frequency_max=16000, fft_samples=2048)
    wave_config = WaveformConfig(height=200, wave_color='rgb(0, 150, 255)')

    viz = AudioVisualizer(spectrogram_config=spec_config, waveform_config=wave_config)
    viz.display_from_file('audio.wav')

Example::

    import numpy as np

    audio_data = np.random.randn(16000)  # 1 second at 16kHz
    viz.display_from_array(audio_data, sample_rate=16000)
"""

import base64
import dataclasses
import io
import json
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, TypeVar, Union

from IPython.display import HTML, display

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

try:
    import numpy as np  # type: ignore[import-not-found]

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    if TYPE_CHECKING:
        import numpy as np  # type: ignore[import-not-found]

try:
    import soundfile as sf  # type: ignore[import-not-found]

    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False
    if TYPE_CHECKING:
        import soundfile as sf  # type: ignore[import-not-found]

T = TypeVar("T")


def _dataclass_from_dict(klass: type[T], d: Any) -> T:
    """Convert dictionary to dataclass instance.

    Simple conversion that filters dictionary keys to only include valid dataclass fields.
    This is sufficient for the simple, non-nested dataclass configs used in this package.

    Args:
        klass: The dataclass type to instantiate.
        d: Dictionary with configuration values, or existing instance, or list.

    Returns:
        Instance of klass populated with values from d.

    Note:
        For list inputs, recursively converts each element.
        For non-dict/non-list inputs, returns as-is.
    """
    # Handle list inputs (for regions config)
    if isinstance(d, list):
        if hasattr(klass, "__args__"):
            # Extract inner type from List[T]
            inner_type = klass.__args__[0]  # type: ignore[attr-defined]
            return [_dataclass_from_dict(inner_type, item) for item in d]  # type: ignore[return-value]
        return d  # type: ignore[return-value]

    # Handle non-dict inputs (already converted or primitives)
    if not isinstance(d, dict):
        return d  # type: ignore[return-value]

    # Convert dict to dataclass
    try:
        # Get valid field names for this dataclass
        valid_fields = {f.name for f in dataclasses.fields(klass)}  # type: ignore[arg-type]

        # Filter to only include valid fields
        filtered = {k: v for k, v in d.items() if k in valid_fields}

        # Recursively handle nested dataclasses if needed
        fieldtypes = {f.name: f.type for f in dataclasses.fields(klass)}  # type: ignore[arg-type]
        converted = {}
        for key, value in filtered.items():
            field_type = fieldtypes[key]
            # Handle Optional[List[Type]] - check if field type has list origin
            if hasattr(field_type, "__origin__"):
                # Unwrap Optional to get the actual type
                if hasattr(field_type, "__args__"):
                    args = field_type.__args__
                    # Filter out NoneType for Optional
                    non_none_args = [arg for arg in args if arg is not type(None)]
                    if non_none_args:
                        field_type = non_none_args[0]

            # Recursively convert if value is dict or list
            if isinstance(value, (dict, list)) and dataclasses.is_dataclass(field_type):
                converted[key] = _dataclass_from_dict(field_type, value)
            else:
                converted[key] = value

        return klass(**converted)  # type: ignore[return-value]
    except (TypeError, AttributeError, KeyError):
        # If conversion fails, return input as-is
        return d  # type: ignore[return-value]


class AudioVisualizer:
    """Interactive audio waveform and spectrogram visualizer for Jupyter notebooks.

    This class provides methods to visualize audio files or raw audio arrays with
    synchronized waveform and spectrogram displays powered by WaveSurfer.js.

    Args:
        spectrogram_config (SpectrogramConfig or dict, optional): Configuration for spectrogram display.
        waveform_config (WaveformConfig or dict, optional): Configuration for waveform display.
        regions_config (RegionsPluginConfig or dict, optional): Configuration for regions display.

    Attributes:
        spectrogram_config (SpectrogramConfig): Configuration for the spectrogram display.
        waveform_config (WaveformConfig): Configuration for the waveform display.
        regions_config (RegionsPluginConfig): Configuration for the regions display.

    Example::

        from wavesurfer_jupyter import AudioVisualizer, SpectrogramConfig

        spec_config = SpectrogramConfig(height=512, frequency_max=16000)
        viz = AudioVisualizer(spectrogram_config=spec_config)
        viz.display_from_file('audio.wav')
    """

    # Maximum zoom level in pixels per second (prevents browser performance issues)
    _MAX_ZOOM_PX_PER_SEC = 1000

    # MIME type mappings
    _MIME_TYPES = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
    }

    # Default color palette for regions (pleasant blues, greens, purples)
    # Ignore formatting for this variable

    # fmt: off
    _DEFAULT_REGION_COLORS = [
        "rgba(70, 130, 180, 0.3)",   # Steel Blue
        "rgba(60, 179, 113, 0.3)",   # Medium Sea Green
        "rgba(147, 112, 219, 0.3)",  # Medium Purple
        "rgba(100, 149, 237, 0.3)",  # Cornflower Blue
        "rgba(72, 209, 204, 0.3)",   # Medium Turquoise
        "rgba(138, 43, 226, 0.3)",   # Blue Violet
        "rgba(64, 224, 208, 0.3)",   # Turquoise
        "rgba(123, 104, 238, 0.3)",  # Medium Slate Blueb
    ]
    # fmt: on

    @staticmethod
    def _init_config(
        config: Union[T, dict, list, None],
        config_class: type[T],
        allow_list: bool = False,
        list_wrapper_field: Optional[str] = None,
        allow_none: bool = False
    ) -> Optional[T]:
        """Initialize a configuration object from various input types.

        Unified configuration initialization that handles all config types consistently.

        Args:
            config: Configuration input (None, config_class instance, dict, or list).
            config_class: The configuration class to instantiate.
            allow_list: Whether to allow list input. Default: False.
            list_wrapper_field: Field name to use when wrapping a list (e.g., 'regions', 'plots').
                If None and allow_list=True, uses 'regions' for backward compatibility.
            allow_none: Whether to return None for None input. Default: False (creates default instance).

        Returns:
            Instance of config_class, or None if allow_none=True and config is None.

        Raises:
            TypeError: If config type is invalid.

        Example::

            # Default config (creates instance with defaults)
            cfg = _init_config(None, WaveformConfig)

            # Allow None return
            cfg = _init_config(None, CustomPlotsConfig, allow_none=True)  # Returns None

            # List input for regions
            cfg = _init_config([region1, region2], RegionsPluginConfig, allow_list=True, list_wrapper_field='regions')

            # List input for custom plots
            cfg = _init_config([plot1, plot2], CustomPlotsConfig, allow_list=True, list_wrapper_field='plots')
        """
        # Handle None input
        if config is None:
            return None if allow_none else config_class()

        # Already correct type - pass through
        if isinstance(config, config_class):
            return config

        # Convert dict to dataclass
        if isinstance(config, dict):
            return _dataclass_from_dict(config_class, config)

        # Handle list input
        if isinstance(config, list):
            if not allow_list:
                config_name = config_class.__name__
                raise TypeError(f"{config_name} does not support list input")

            # Determine the field name to wrap the list
            field_name = list_wrapper_field or 'regions'  # Default for backward compatibility
            return config_class(**{field_name: config})  # type: ignore[return-value]

        # Invalid type
        config_name = config_class.__name__
        valid_types = f"{config_name} instance or dict"
        if allow_list:
            item_type = list_wrapper_field or "items"
            valid_types += f" or list of {item_type}"
        raise TypeError(
            f"{config_name.replace('Config', '').lower()}_config must be {valid_types}"
        )

    def __init__(
        self,
        spectrogram_config: Optional[Union[SpectrogramConfig, dict]] = None,
        waveform_config: Optional[Union[WaveformConfig, dict]] = None,
        regions_config: Optional[Union[RegionsPluginConfig, dict, list[RegionConfig]]] = None,
        timeline_config: Optional[Union[TimelineConfig, dict]] = None,
        hover_config: Optional[Union[HoverConfig, dict]] = None,
        custom_plots_config: Optional[Union[CustomPlotsConfig, dict, list[CustomPlotConfig]]] = None,
    ):
        """Initialize the AudioVisualizer.

        Args:
            spectrogram_config (SpectrogramConfig or dict, optional): Spectrogram configuration.
                Can be a SpectrogramConfig instance or a dict with configuration overrides.
            waveform_config (WaveformConfig or dict, optional): Waveform configuration.
                Can be a WaveformConfig instance or a dict with configuration overrides.
            regions_config (RegionsPluginConfig, dict, or List[RegionConfig], optional):
                Regions configuration. Can be:
                - A RegionsPluginConfig instance
                - A dict with configuration overrides
                - A list of RegionConfig objects (shorthand for common use case)
            timeline_config (TimelineConfig or dict, optional): Timeline configuration.
                Can be a TimelineConfig instance or a dict with configuration overrides.
            hover_config (HoverConfig or dict, optional): Hover plugin configuration.
                Can be a HoverConfig instance or a dict with configuration overrides.
            custom_plots_config (CustomPlotsConfig, dict, or List[CustomPlotConfig], optional):
                Custom plot overlays configuration. Can be:
                - A CustomPlotsConfig instance
                - A dict with configuration overrides
                - A list of CustomPlotConfig objects (shorthand for common use case)

        Raises:
            TypeError: If config arguments are not of the correct type.

        Example::

            spec_config = SpectrogramConfig(height=512, frequency_max=16000)
            wave_config = WaveformConfig(wave_color='rgb(0, 150, 255)')
            viz = AudioVisualizer(spec_config, wave_config)

        Example::

            viz = AudioVisualizer(
                spectrogram_config={'height': 512, 'frequency_max': 16000},
                waveform_config={'wave_color': 'rgb(0, 150, 255)'}
            )

        Example with regions::

            from wavesurfer_jupyter import RegionConfig
            regions = [
                RegionConfig(start=0.5, end=1.2, content="hello"),
                RegionConfig(start=1.5, end=2.0, content="world"),
            ]
            viz = AudioVisualizer(regions_config=regions)
        """
        self.spectrogram_config = self._init_config(spectrogram_config, SpectrogramConfig)
        self.waveform_config = self._init_config(waveform_config, WaveformConfig)
        self.regions_config = self._init_config(
            regions_config, RegionsPluginConfig, allow_list=True, list_wrapper_field='regions'
        )
        self.timeline_config = self._init_config(timeline_config, TimelineConfig)
        self.hover_config = self._init_config(hover_config, HoverConfig)
        self.custom_plots_config = self._init_config(
            custom_plots_config, CustomPlotsConfig, allow_list=True, list_wrapper_field='plots', allow_none=True
        )

    def display_from_file(self, audio_path: Union[str, Path]) -> HTML:
        """Display waveform and spectrogram from an audio file.

        Args:
            audio_path (str or Path): Path to the audio file. Supported formats include
                WAV, MP3, OGG, FLAC, and M4A.

        Returns:
            IPython.display.HTML: HTML object for display in Jupyter notebook.

        Raises:
            FileNotFoundError: If the audio file does not exist.
            ValueError: If the file format is not supported.

        Example::

            viz = AudioVisualizer()
            viz.display_from_file('speech.wav')

        Note:
            Large audio files (>10 MB) will trigger a warning, as embedding them as base64
            in HTML can cause browser performance issues. For production use with large files,
            consider hosting audio on a separate server.
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Check file size and warn for large files
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        if file_size_mb > 10:
            import warnings
            warnings.warn(
                f"Audio file is {file_size_mb:.1f} MB. Large files embedded as base64 in HTML "
                f"may cause browser performance issues. For production use, consider hosting "
                f"audio files on a separate server instead of embedding them.",
                UserWarning,
                stacklevel=2
            )

        mime_type = self._get_mime_type(audio_path)

        with open(audio_path, "rb") as f:
            audio_data = base64.b64encode(f.read()).decode()

        # Get sampling rate, if possible
        sample_rate = None
        if SOUNDFILE_AVAILABLE:
            try:
                with sf.SoundFile(audio_path) as snd_file:
                    sample_rate = snd_file.samplerate
            except Exception:
                pass

        return self._render_visualization(audio_data, mime_type, sample_rate=sample_rate)

    def display_from_array(
        self,
        audio_array: "np.ndarray",
        sample_rate: int = 16_000,
        format: str = "wav",
        regions: Optional[Union[list[RegionConfig], list[dict], list[tuple], list]] = None,
    ) -> HTML:
        """Display waveform and spectrogram from raw audio data.

        Args:
            audio_array (np.ndarray): NumPy array containing audio samples.
                Can be 1D (mono) or 2D (multichannel, shape: [samples, channels]).
                Audio values should be in the range [-1.0, 1.0] (float) or
                appropriate integer range for the bit depth.
            sample_rate (int): Sample rate of the audio in Hz. Default: 16000.
            format (str): Audio format for encoding ('wav', 'flac', 'ogg'). Default: 'wav'.
            regions (list, optional): List of region annotations to display.
                Supports multiple formats:
                - List of tuples: [(start, end, id_), ...]
                - List of SimpleRegion instances
                - List of RegionConfig instances
                - List of dicts with 'start', 'end', 'id_' keys
                Example: [(0.0, 0.5, 'word1'), (0.5, 1.0, 'word2')]. Default: None.

        Returns:
            IPython.display.HTML: HTML object for display in Jupyter notebook.

        Raises:
            ImportError: If required dependencies (numpy, soundfile) are not installed.
            ValueError: If audio_array has invalid shape or format is not supported.

        Example::

            import numpy as np

            viz = AudioVisualizer()
            audio = np.random.randn(16000)  # 1 second of noise
            viz.display_from_array(audio, sample_rate=16000)

        Example with regions (tuple format)::

            import numpy as np

            audio = np.random.randn(16000)
            regions = [
                (0.0, 0.5, 'word1'),
                (0.5, 1.0, 'word2'),
            ]
            viz = AudioVisualizer()
            viz.display_from_array(audio, sample_rate=16000, regions=regions)

        Example with regions (dict format)::

            import numpy as np

            audio = np.random.randn(16000)
            regions = [
                {'start': 0.0, 'end': 0.5, 'id_': 'word1', 'content': 'hello'},
                {'start': 0.5, 'end': 1.0, 'id_': 'word2', 'content': 'world'},
            ]
            viz = AudioVisualizer()
            viz.display_from_array(audio, sample_rate=16000, regions=regions)
        """
        if not NUMPY_AVAILABLE:
            raise ImportError("NumPy is required for display_from_array. Install it with: pip install numpy")

        if not SOUNDFILE_AVAILABLE:
            raise ImportError("soundfile is required for display_from_array. Install it with: pip install soundfile")

        # Validate array
        if not NUMPY_AVAILABLE or not isinstance(audio_array, np.ndarray):
            raise ValueError("audio_array must be a NumPy ndarray")

        if audio_array.ndim > 2:
            raise ValueError(f"audio_array must be 1D or 2D, got {audio_array.ndim}D")

        # Normalize format
        format = format.lower().lstrip(".")
        if format not in ["wav", "flac", "ogg"]:
            raise ValueError(f"Unsupported format: {format}. Supported formats: 'wav', 'flac', 'ogg'")

        # Encode audio to bytes
        audio_bytes = self._encode_array_to_bytes(audio_array, sample_rate, format)

        # Base64 encode
        audio_data = base64.b64encode(audio_bytes).decode()

        # Get MIME type
        mime_type = self._MIME_TYPES.get(f".{format}", "audio/wav")

        # Handle regions parameter
        if regions is not None:
            # Import normalize_regions here to avoid circular imports
            from wavesurfer_jupyter.region_utils import normalize_regions

            # Store original regions config
            original_regions = self.regions_config.regions if self.regions_config else None

            # Normalize regions to RegionConfig objects
            region_configs = normalize_regions(regions, validate=True)

            # Temporarily update regions config
            if self.regions_config is None:
                self.regions_config = RegionsPluginConfig(regions=region_configs)
            else:
                self.regions_config.regions = region_configs

            # Render with regions
            result = self._render_visualization(audio_data, mime_type, sample_rate)

            # Restore original regions
            if self.regions_config is not None:
                self.regions_config.regions = original_regions

            return result
        else:
            return self._render_visualization(audio_data, mime_type, sample_rate)

    def _get_mime_type(self, audio_path: Path) -> str:
        """Determine MIME type from file extension."""
        suffix = audio_path.suffix.lower()
        return self._MIME_TYPES.get(suffix, "audio/mpeg")

    def _assign_region_colors(self, regions: list[RegionConfig]) -> list[RegionConfig]:
        """Auto-assign colors to regions that don't have one.

        Args:
            regions: List of regions to process.

        Returns:
            List of regions with colors assigned (cycles through default palette).
        """
        colored_regions = []
        for idx, region in enumerate(regions):
            if region.color is None:
                # Create a new region with auto-assigned color
                color_idx = idx % len(self._DEFAULT_REGION_COLORS)
                colored_region = RegionConfig(
                    start=region.start,
                    end=region.end,
                    content=region.content,
                    color=self._DEFAULT_REGION_COLORS[color_idx],
                    drag=region.drag,
                    resize=region.resize,
                    channel_idx=region.channel_idx,
                    id_=region.id_,
                )
                colored_regions.append(colored_region)
            else:
                colored_regions.append(region)
        return colored_regions

    def _encode_array_to_bytes(self, audio_array: "np.ndarray", sample_rate: int, format: str) -> bytes:
        """Encode NumPy array to audio file bytes."""
        assert SOUNDFILE_AVAILABLE, "soundfile library is required for encoding audio."
        buffer = io.BytesIO()

        # Ensure proper shape for soundfile
        if audio_array.ndim == 1:
            audio_array = audio_array.reshape(-1, 1)

        sf.write(buffer, audio_array, sample_rate, format=format.upper())
        buffer.seek(0)

        return buffer.read()

    def _build_waveform_config_dict(self, sample_rate: Optional[int], is_scrollable: bool) -> dict:
        """Build waveform configuration dictionary for JavaScript.

        Args:
            sample_rate: Optional sample rate to add to config.
            is_scrollable: Whether scrollable mode is enabled.

        Returns:
            Dictionary with waveform configuration.
        """
        waveform_js_dict = self.waveform_config.to_js_dict()

        # Handle scrollable specific settings
        if is_scrollable:
            # If zoom_level is set, override minPxPerSec for initial zoom
            current_zoom = self.waveform_config.zoom_level or self.waveform_config.min_px_per_sec
            waveform_js_dict["minPxPerSec"] = current_zoom
            waveform_js_dict["autoScroll"] = self.waveform_config.auto_scroll

        # Add sample rate if provided
        if sample_rate:
            waveform_js_dict["sampleRate"] = sample_rate

        return waveform_js_dict

    def _format_js_value(self, value) -> str:
        """Format a Python value for JavaScript."""
        if isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, str):
            return f"'{value}'"
        elif value is None:
            return "null"
        else:
            return str(value)


    def _render_visualization(
        self,
        audio_data: str,
        mime_type: str,
        sample_rate: Optional[int] = None,
    ) -> HTML:
        """
        Render the HTML visualization with WaveSurfer.js.

        Args:
            audio_data: Base64-encoded audio data.
            mime_type: MIME type of the audio.
            sample_rate: Optional sample rate hint for WaveSurfer.

        Returns:
            HTML object for display.
        """
        viz_id = f"waveform-{uuid.uuid4().hex[:8]}"

        # Check scrollable mode
        is_scrollable = self.waveform_config.scrollable

        # Get JavaScript-friendly dictionaries from dataclasses
        spectrogram_js_dict = self.spectrogram_config.to_js_dict()
        waveform_js_dict = self.waveform_config.to_js_dict()

        # Handle scrollable specific settings
        current_zoom = 0
        if is_scrollable:
            # If zoom_level is set, override minPxPerSec for initial zoom
            current_zoom = self.waveform_config.zoom_level
            if current_zoom is None:
                current_zoom = self.waveform_config.min_px_per_sec

            waveform_js_dict["minPxPerSec"] = current_zoom

            # Set autoScroll
            waveform_js_dict["autoScroll"] = self.waveform_config.auto_scroll
        else:
            # Ensure defaults are respected for non-scrollable mode
            pass

        # Add sample rate if provided
        if sample_rate:
            waveform_js_dict["sampleRate"] = sample_rate

        # Convert to JS object strings
        spectrogram_js = json.dumps(spectrogram_js_dict)

        # Format waveform config entries for inline JavaScript
        waveform_entries: str = ",".join([f"{k}: {self._format_js_value(v)}" for k, v in waveform_js_dict.items()])

        # Process regions
        has_regions = self.regions_config.regions is not None and len(self.regions_config.regions) > 0
        regions_js_array = "[]"
        regions_plugin_config_js = "{}"

        if has_regions:
            # Auto-assign colors to regions without colors
            assert self.regions_config.regions is not None  # Checked in has_regions condition
            colored_regions = self._assign_region_colors(self.regions_config.regions)

            # Convert regions to JS array
            regions_dicts = [region.to_js_dict() for region in colored_regions]
            regions_js_array = json.dumps(regions_dicts)

            # Get regions plugin config (without the regions themselves)
            regions_plugin_dict = self.regions_config.to_js_dict()
            regions_plugin_config_js = json.dumps(regions_plugin_dict)

        # Build regions import and plugin registration if needed
        regions_import = ""
        regions_plugin_init = ""
        regions_add_code = ""

        enable_replay = self.regions_config.enable_region_replay
        if has_regions:
            cdn_url = "https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist/plugins/regions.esm.js"
            regions_import = f"import Regions from '{cdn_url}';"
            regions_plugin_init = (
                f"const regionsPlugin = ws.registerPlugin(Regions.create({regions_plugin_config_js}));"
            )

            # Build region replay handler with checkbox control
            region_replay_handler = ""
            if enable_replay:
                region_replay_handler = (
                    """
                // Region replay state
                let activeRegion = null;
                let replayEnabled = false;
                let isReplayingRegion = false;

                // Handle region click to select and play
                regionsPlugin.on('region-clicked', (region, e) => {
                    e.stopPropagation();
                    activeRegion = region;
                    
                    // Play the region
                    region.play();
                    isReplayingRegion = true;
                    
                    // Update play button
                    playButton.textContent = '⏸ Pause';
                });

                // Handle region playback end
                regionsPlugin.on('region-out', (region) => {
                    if (isReplayingRegion && replayEnabled && activeRegion === region) {
                        region.play();
                    }
                });

                // Handle checkbox change
                const replayCheckbox = document.getElementById('replay-checkbox-"""
                    + viz_id
                    + """');
                if (replayCheckbox) {
                    replayCheckbox.addEventListener('change', (e) => {
                        replayEnabled = e.target.checked;
                        
                        // If disabling replay while playing, stop after current iteration
                        if (!replayEnabled) {
                            // isReplayingRegion will be set to false on next region-out
                        }
                        
                        // If enabling replay and a region is active and playing, ensure it loops
                        if (replayEnabled && activeRegion && ws.isPlaying() && isReplayingRegion) {
                            // Will loop on next region-out event
                        }
                    });
                }

                // Clear active region when playback stops
                ws.on('pause', () => {
                    if (!ws.isPlaying()) {
                        isReplayingRegion = false;
                    }
                });

                ws.on('finish', () => {
                    isReplayingRegion = false;
                    activeRegion = null;
                });
                """
                )

            regions_add_code = f"""
            // Add regions after audio is loaded
            ws.on('ready', () => {{
                const regionsData = {regions_js_array};
                regionsData.forEach(regionData => {{
                    const region = regionsPlugin.addRegion(regionData);

                    // Apply text styling if specified
                    if (region.element) {{
                        const textEl = region.element.querySelector('[part="region-content"]');
                        if (textEl) {{
                            if (regionData.textColor) {{
                                textEl.style.color = regionData.textColor;
                            }}
                            if (regionData.fontSize) {{
                                textEl.style.fontSize = regionData.fontSize;
                            }}
                            if (regionData.fontFamily) {{
                                textEl.style.fontFamily = regionData.fontFamily;
                            }}
                        }}
                    }}
                }});
            }});

            {region_replay_handler}
            """

        # Build replay checkbox HTML if regions with replay are enabled
        replay_checkbox_html = ""
        if has_regions and enable_replay:
            replay_checkbox_html = f"""
            <label style="margin-left: 15px; cursor: pointer; user-select: none;">
                <input type="checkbox" id="replay-checkbox-{viz_id}" style="cursor: pointer; margin-right: 5px;">
                Replay region
            </label>
            """

        # Build timeline components
        timeline_import = ""
        timeline_init = ""
        timeline_plugin_url = "https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist/plugins/timeline.esm.js"

        # Always enable timeline (works with both scrollable and non-scrollable waveforms)
        timeline_config = getattr(self, "timeline_config", None) or TimelineConfig()
        if isinstance(timeline_config, dict):
            timeline_config: TimelineConfig = _dataclass_from_dict(TimelineConfig, timeline_config)

        timeline_js_dict = timeline_config.to_js_dict()

        # Don't specify a container - let the timeline plugin insert itself
        # This way it will be inside the same scrolling wrapper as the waveform (if scrollable)
        timeline_js = json.dumps(timeline_js_dict)

        timeline_import = f"import Timeline from '{timeline_plugin_url}';"
        timeline_init = f"ws.registerPlugin(Timeline.create({timeline_js}));"

        # Build hover plugin configuration
        hover_import = "import Hover from 'https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist/plugins/hover.esm.js';"
        hover_config = getattr(self, "hover_config", None) or HoverConfig()
        if isinstance(hover_config, dict):
            hover_config: HoverConfig = _dataclass_from_dict(HoverConfig, hover_config)

        hover_js_dict = hover_config.to_js_dict()
        # Add formatTimeCallback to show milliseconds
        # We need to manually construct this because formatTimeCallback is a function
        hover_params = []
        for key, value in hover_js_dict.items():
            hover_params.append(f"{key}: {json.dumps(value)}")
        hover_params.append(
            "formatTimeCallback: (seconds) => {"
            + "const s = Math.floor(seconds);"
            + "const ms = Math.floor((seconds - s) * 1000);"
            + "return `${s}s ${ms}ms`;"
            + "}"
        )
        hover_js = "{" + ", ".join(hover_params) + "}"
        hover_init = f"ws.registerPlugin(Hover.create({hover_js}));"

        # Build zoom control if scrollable
        zoom_control_html = ""
        zoom_handler_js = ""

        if is_scrollable:
            min_zoom = self.waveform_config.min_px_per_sec
            max_zoom = 1000  # Reasonable max

            # Ensure current_zoom is valid for the slider
            if current_zoom and current_zoom < min_zoom:
                current_zoom = min_zoom

            label_style = (
                "margin-left: 15px; display: flex; align-items: center; "
                "gap: 5px; font-family: sans-serif; font-size: 14px;"
            )
            input_style = "width: 100px;"
            zoom_control_html = f"""
            <label style="{label_style}">
                Zoom:
                <input type="range" id="zoom-{viz_id}" min="{min_zoom}"
                       max="{max_zoom}" value="{current_zoom}"
                       style="{input_style}">
            </label>
            """

            zoom_handler_js = f"""
            // Update zoom level on slider change (wait for decode event)
            ws.once('decode', () => {{
                const zoomSlider = document.getElementById('zoom-{viz_id}');
                if (zoomSlider) {{
                    zoomSlider.addEventListener('input', (e) => {{
                        const minPxPerSec = e.target.valueAsNumber;
                        ws.zoom(minPxPerSec);
                    }});
                }}
            }});
            """

        controls_style = "margin-bottom: 10px; display: flex; align-items: center; flex-wrap: wrap;"
        button_style = (
            "padding: 8px 16px; cursor: pointer; border: 1px solid #ccc; border-radius: 4px; background: #f5f5f5;"
        )
        time_style = "margin-left: 10px; font-family: monospace;"
        viz_style = "width: 100%; border: 1px solid #ddd; border-radius: 4px; background-color: transparent;"

        # Build custom plots HTML and JavaScript
        custom_plots_html = ""
        custom_plots_js = ""

        if self.custom_plots_config is not None:
            plots_config = self.custom_plots_config

            # Generate HTML for plot containers
            plots_containers = []
            for idx, plot in enumerate(plots_config.plots):
                plot_id = f"{viz_id}-plot-{idx}"
                margin_top = plots_config.spacing if idx > 0 else 0

                plot_style = (
                    f"width: 100%; height: {plot.height}px; "
                    f"margin-top: {margin_top}px; margin-bottom: 5px; "
                    f"border: 1px solid #ddd; border-radius: 4px; "
                    f"background-color: {plot.background_color}; "
                    f"position: relative;"
                )

                label_html = ""
                if plot.label:
                    label_style = (
                        "position: absolute; left: 5px; top: 5px; "
                        f"color: {plot.y_axis_label_color}; "
                        "font-family: sans-serif; font-size: 12px; "
                        "font-weight: bold; background: rgba(255, 255, 255, 0.7); "
                        "padding: 2px 5px; border-radius: 3px; z-index: 10;"
                    )
                    label_html = f'<div style="{label_style}">{plot.label}</div>'

                plot_html = f'''
            <div style="{plot_style}">
                {label_html}
                <canvas id="{plot_id}" style="width: 100%; height: 100%; display: block;"></canvas>
            </div>
            '''
                plots_containers.append(plot_html)

            custom_plots_html = "\n".join(plots_containers)

            # Generate JavaScript data embedding and rendering code
            plots_data = plots_config.to_js_dict()
            plots_data_json = json.dumps(plots_data)

            custom_plots_js = f'''
            // Custom plots rendering
            const customPlotsData = {plots_data_json};

            const customPlots = customPlotsData.plots.map((plotData, plotIdx) => {{
                const canvas = document.getElementById('{viz_id}-plot-' + plotIdx);
                if (!canvas) return null;

                const ctx = canvas.getContext('2d');

                // Set canvas resolution to match display size
                const updateCanvasSize = () => {{
                    const rect = canvas.getBoundingClientRect();
                    canvas.width = rect.width * window.devicePixelRatio;
                    canvas.height = rect.height * window.devicePixelRatio;
                    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
                }};
                updateCanvasSize();

                // Calculate Y-axis range
                let yMin = plotData.yMin;
                let yMax = plotData.yMax;

                if (plotData.normalize) {{
                    yMin = 0;
                    yMax = 1;
                }} else if (yMin === undefined || yMax === undefined) {{
                    // Auto-scale
                    yMin = Math.min(...plotData.values);
                    yMax = Math.max(...plotData.values);
                    const range = yMax - yMin;
                    const padding = range * 0.1;
                    yMin -= padding;
                    yMax += padding;
                }}

                const drawPlot = (startTime, endTime) => {{
                    const rect = canvas.getBoundingClientRect();
                    const width = rect.width;
                    const height = rect.height;

                    // Clear canvas
                    ctx.clearRect(0, 0, width, height);

                    // Filter data to visible time range
                    const visibleIndices = [];
                    for (let i = 0; i < plotData.times.length; i++) {{
                        if (plotData.times[i] >= startTime && plotData.times[i] <= endTime) {{
                            visibleIndices.push(i);
                        }}
                    }}

                    if (visibleIndices.length === 0) return;

                    // Draw grid if enabled
                    if (plotData.showGrid) {{
                        ctx.strokeStyle = plotData.gridColor;
                        ctx.lineWidth = 1;
                        const numLines = 5;
                        for (let i = 0; i <= numLines; i++) {{
                            const y = (height / numLines) * i;
                            ctx.beginPath();
                            ctx.moveTo(0, y);
                            ctx.lineTo(width, y);
                            ctx.stroke();
                        }}
                    }}

                    // Draw Y-axis labels if enabled
                    if (plotData.showYAxis) {{
                        ctx.fillStyle = plotData.yAxisLabelColor;
                        ctx.font = '10px sans-serif';
                        ctx.textAlign = 'right';

                        const labelValues = [yMax, (yMax + yMin) / 2, yMin];
                        const labelPositions = [15, height / 2, height - 5];

                        labelValues.forEach((value, idx) => {{
                            ctx.fillText(value.toFixed(2), width - 5, labelPositions[idx]);
                        }});
                    }}

                    // Normalize values if requested
                    let values = plotData.values;
                    if (plotData.normalize) {{
                        const min = Math.min(...values);
                        const max = Math.max(...values);
                        const range = max - min;
                        values = values.map(v => (v - min) / range);
                    }}

                    // Map time and value to canvas coordinates
                    const mapX = (time) => ((time - startTime) / (endTime - startTime)) * width;
                    const mapY = (value) => height - ((value - yMin) / (yMax - yMin)) * height;

                    // Draw fill if specified
                    if (plotData.fillColor) {{
                        ctx.fillStyle = plotData.fillColor;
                        ctx.beginPath();
                        ctx.moveTo(mapX(plotData.times[visibleIndices[0]]), height);

                        for (const i of visibleIndices) {{
                            ctx.lineTo(mapX(plotData.times[i]), mapY(values[i]));
                        }}

                        ctx.lineTo(mapX(plotData.times[visibleIndices[visibleIndices.length - 1]]), height);
                        ctx.closePath();
                        ctx.fill();
                    }}

                    // Draw line
                    ctx.strokeStyle = plotData.lineColor;
                    ctx.lineWidth = plotData.lineWidth;
                    ctx.lineCap = 'round';
                    ctx.lineJoin = 'round';
                    ctx.beginPath();

                    const firstIdx = visibleIndices[0];
                    ctx.moveTo(mapX(plotData.times[firstIdx]), mapY(values[firstIdx]));

                    for (const i of visibleIndices) {{
                        ctx.lineTo(mapX(plotData.times[i]), mapY(values[i]));
                    }}

                    ctx.stroke();
                }};

                return {{ canvas, drawPlot, plotData }};
            }});

            // Function to redraw all custom plots
            const redrawCustomPlots = () => {{
                if (!ws.getDuration()) return;

                const duration = ws.getDuration();
                let startTime = 0;
                let endTime = duration;

                // If scrollable, get visible time range
                if ({str(is_scrollable).lower()}) {{
                    const waveformWrapper = ws.getWrapper();
                    if (waveformWrapper) {{
                        const scrollLeft = waveformWrapper.scrollLeft;
                        const scrollWidth = waveformWrapper.scrollWidth;
                        const clientWidth = waveformWrapper.clientWidth;

                        startTime = (scrollLeft / scrollWidth) * duration;
                        endTime = ((scrollLeft + clientWidth) / scrollWidth) * duration;
                    }}
                }}

                customPlots.forEach(plot => {{
                    if (plot) plot.drawPlot(startTime, endTime);
                }});
            }};

            // Redraw on various events
            ws.on('decode', redrawCustomPlots);
            ws.on('zoom', redrawCustomPlots);
            ws.on('scroll', redrawCustomPlots);
            ws.on('redraw', redrawCustomPlots);

            // Handle window resize
            window.addEventListener('resize', () => {{
                customPlots.forEach(plot => {{
                    if (plot) {{
                        const rect = plot.canvas.getBoundingClientRect();
                        plot.canvas.width = rect.width * window.devicePixelRatio;
                        plot.canvas.height = rect.height * window.devicePixelRatio;
                        const ctx = plot.canvas.getContext('2d');
                        ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
                    }}
                }});
                redrawCustomPlots();
            }});
            '''

        html_content = f'''
        <div style="{controls_style}">
            <button id="play-{viz_id}" style="{button_style}">
                ▶ Play
            </button>
            <span id="time-{viz_id}" style="{time_style}">0:00 / 0:00</span>
            {replay_checkbox_html}
            {zoom_control_html}
        </div>

        {custom_plots_html}

        <div id="{viz_id}" style="{viz_style}"></div>

        <script type="module">
            import WaveSurfer from 'https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist/wavesurfer.esm.js';
            import Spectrogram from 'https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist/plugins/spectrogram.esm.js';
            {regions_import}
            {timeline_import}
            {hover_import}

            // Create WaveSurfer instance
            const ws = WaveSurfer.create({{
                container: '#{viz_id}',
                {waveform_entries}
            }});

            // Register spectrogram plugin
            ws.registerPlugin(
                Spectrogram.create({spectrogram_js})
            );

            // Register regions plugin if configured
            {regions_plugin_init}

            // Register timeline plugin if configured
            {timeline_init}

            // Register hover plugin
            {hover_init}

            // Load audio from base64 data URL
            const audioData = 'data:{mime_type};base64,{audio_data}';
            ws.load(audioData);

            {regions_add_code}

            {custom_plots_js}

            // Play/pause button handler
            const playButton = document.getElementById('play-{viz_id}');
            const timeDisplay = document.getElementById('time-{viz_id}');

            playButton.onclick = () => {{
                ws.playPause();
                playButton.textContent = ws.isPlaying() ? '⏸ Pause' : '▶ Play';
            }};

            // Format time helper with milliseconds
            const formatTime = (t) => {{
                const mins = Math.floor(t / 60);
                const secs = Math.floor(t % 60);
                const ms = Math.floor((t % 1) * 1000);
                return `${{mins}}:${{secs.toString().padStart(2, '0')}}.${{ms.toString().padStart(3, '0')}}`;
            }};

            // Update time display during playback
            ws.on('audioprocess', () => {{
                const current = ws.getCurrentTime();
                const duration = ws.getDuration();
                timeDisplay.textContent = `${{formatTime(current)}} / ${{formatTime(duration)}}`;
            }});

            // Click on waveform to play
            ws.on('interaction', () => {{
                ws.play();
                playButton.textContent = '⏸ Pause';
            }});

            // Log spectrogram ready event
            ws.on('spectrogram-ready', () => {{
                console.log('Spectrogram rendered for {viz_id}');
            }});

            // Click on spectrogram to seek
            ws.on('spectrogram-click', (relativeX) => {{
                ws.setTime(relativeX * ws.getDuration());
            }});
            
            // Zoom handler
            {zoom_handler_js}

            // Reset button text when finished
            ws.on('finish', () => {{
                playButton.textContent = '▶ Play';
            }});
        </script>
        '''

        return HTML(html_content)

    def _format_js_value(self, value) -> str:
        """Format a Python value for JavaScript."""
        if isinstance(value, bool):
            return "true" if value else "false"
        elif isinstance(value, str):
            return f"'{value}'"
        elif value is None:
            return "null"
        else:
            return str(value)


# Convenience functions for quick usage
def display_audio_file(
    audio_path: Union[str, Path],
    spectrogram_config: Optional[Union[SpectrogramConfig, dict]] = None,
    waveform_config: Optional[Union[WaveformConfig, dict]] = None,
    regions_config: Optional[Union[RegionsPluginConfig, dict, list[RegionConfig]]] = None,
) -> HTML:
    """Display audio file with waveform and spectrogram.

    Args:
        audio_path (str or Path): Path to audio file.
        spectrogram_config (SpectrogramConfig or dict, optional): Custom spectrogram configuration.
        waveform_config (WaveformConfig or dict, optional): Custom waveform configuration.
        regions_config (RegionsPluginConfig, dict, or List[RegionConfig], optional):
            Regions configuration.

    Returns:
        IPython.display.HTML: HTML object for display in Jupyter notebook.

    Example::

        from wavesurfer_jupyter import display_audio_file, SpectrogramConfig

        display_audio_file('speech.wav')

        # With custom config
        config = SpectrogramConfig(height=512, frequency_max=16000)
        display_audio_file('speech.wav', spectrogram_config=config)

        # With regions
        from wavesurfer_jupyter import RegionConfig
        regions = [RegionConfig(start=0.5, end=1.2, content="hello")]
        display_audio_file('speech.wav', regions_config=regions)
    """
    viz = AudioVisualizer(spectrogram_config, waveform_config, regions_config)
    html_obj = viz.display_from_file(audio_path)
    display(html_obj)
    return html_obj


def display_audio_array(
    audio_array: "np.ndarray",
    sample_rate: int = 16_000,
    format: str = "wav",
    spectrogram_config: Optional[Union[SpectrogramConfig, dict]] = None,
    waveform_config: Optional[Union[WaveformConfig, dict]] = None,
    regions_config: Optional[Union[RegionsPluginConfig, dict, list[RegionConfig]]] = None,
) -> HTML:
    """Display audio array with waveform and spectrogram.

    Args:
        audio_array (np.ndarray): NumPy array containing audio samples.
        sample_rate (int): Sample rate in Hz. Default: 16000.
        format (str): Audio format for encoding. Default: 'wav'.
        spectrogram_config (SpectrogramConfig or dict, optional): Custom spectrogram configuration.
        waveform_config (WaveformConfig or dict, optional): Custom waveform configuration.
        regions_config (RegionsPluginConfig, dict, or List[RegionConfig], optional):
            Regions configuration.

    Returns:
        IPython.display.HTML: HTML object for display in Jupyter notebook.

    Example::

        import numpy as np
        from wavesurfer_jupyter import display_audio_array, WaveformConfig

        audio = np.random.randn(16000)
        display_audio_array(audio, sample_rate=16000)

        # With custom config
        wave_config = WaveformConfig(wave_color='rgb(0, 150, 255)')
        display_audio_array(audio, sample_rate=16000, waveform_config=wave_config)
    """
    viz = AudioVisualizer(spectrogram_config, waveform_config, regions_config)
    html_obj = viz.display_from_array(audio_array, sample_rate, format)
    display(html_obj)
    return html_obj

def _merge_regions_config(
    base_config: Optional[Union[RegionsPluginConfig, dict]],
    new_regions: list[RegionConfig]
) -> RegionsPluginConfig:
    """Merge new regions with existing regions configuration.

    Args:
        base_config: Existing regions configuration (or None).
        new_regions: New regions to add.

    Returns:
        RegionsPluginConfig with merged regions.

    Raises:
        TypeError: If base_config is not the correct type.
    """
    if base_config is None:
        return RegionsPluginConfig(regions=new_regions)

    if isinstance(base_config, RegionsPluginConfig):
        # Merge regions
        existing_regions = base_config.regions or []
        return RegionsPluginConfig(
            regions=existing_regions + new_regions,
            min_length=base_config.min_length,
            max_length=base_config.max_length,
            drag_selection=base_config.drag_selection,
        )

    if isinstance(base_config, dict):
        # Convert dict and merge
        converted: RegionsPluginConfig = _dataclass_from_dict(RegionsPluginConfig, base_config)
        existing_regions = converted.regions or []
        return RegionsPluginConfig(
            regions=existing_regions + new_regions,
            min_length=converted.min_length,
            max_length=converted.max_length,
            drag_selection=converted.drag_selection,
        )

    raise TypeError("regions_config must be RegionsPluginConfig instance or dict")


def display_audio_with_ctm(
    audio_path: Union[str, Path],
    ctm_path: Union[str, Path],
    file_id: Optional[str] = None,
    confidence_threshold: float = 0.0,
    spectrogram_config: Optional[Union[SpectrogramConfig, dict]] = None,
    waveform_config: Optional[Union[WaveformConfig, dict]] = None,
    regions_config: Optional[Union[RegionsPluginConfig, dict]] = None,
) -> HTML:
    """Display audio file with word-level regions from a CTM transcript.

    This is a convenience function that combines CTM parsing and audio visualization.

    Args:
        audio_path (str or Path): Path to audio file.
        ctm_path (str or Path): Path to CTM (Conversation Time Mark) file.
        file_id (str, optional): Filter CTM by specific file ID. Default: None (parse all).
        confidence_threshold (float): Minimum confidence score for words. Default: 0.0.
        spectrogram_config (SpectrogramConfig or dict, optional): Custom spectrogram configuration.
        waveform_config (WaveformConfig or dict, optional): Custom waveform configuration.
        regions_config (RegionsPluginConfig or dict, optional): Additional regions configuration.
            The regions from the CTM will be added to any regions specified here.

    Returns:
        IPython.display.HTML: HTML object for display in Jupyter notebook.

    Raises:
        FileNotFoundError: If audio or CTM file does not exist.
        ValueError: If CTM file has invalid format.

    Example::

        from wavesurfer_jupyter import display_audio_with_ctm

        display_audio_with_ctm('speech.wav', 'transcript.ctm')

        # With filtering
        display_audio_with_ctm(
            'speech.wav',
            'transcript.ctm',
            file_id='recording_001',
            confidence_threshold=0.5
        )

    Note:
        CTM format: file-id channel start-time duration word [confidence]
    """
    from wavesurfer_jupyter.parsers import parse_ctm

    # Parse CTM file
    ctm_regions = parse_ctm(ctm_path, file_id=file_id, confidence_threshold=confidence_threshold)

    # Merge with existing regions if provided
    final_regions_config = _merge_regions_config(regions_config, ctm_regions)

    # Display with regions
    return display_audio_file(
        audio_path,
        spectrogram_config=spectrogram_config,
        waveform_config=waveform_config,
        regions_config=final_regions_config,
    )


def display_audio_with_json(
    audio_path: Union[str, Path],
    json_path: Union[str, Path, dict],
    start_key: str = "start",
    end_key: str = "end",
    text_key: str = "text",
    segments_key: Optional[str] = None,
    spectrogram_config: Optional[Union[SpectrogramConfig, dict]] = None,
    waveform_config: Optional[Union[WaveformConfig, dict]] = None,
    regions_config: Optional[Union[RegionsPluginConfig, dict]] = None,
) -> HTML:
    """Display audio file with regions from a JSON transcript.

    This is a convenience function that combines JSON parsing and audio visualization.
    Supports multiple JSON formats including Whisper output.

    Args:
        audio_path (str or Path): Path to audio file.
        json_path (str, Path, or dict): Path to JSON transcript file or pre-loaded dict.
        start_key (str): JSON key for start time. Default: "start".
        end_key (str): JSON key for end time. Default: "end".
        text_key (str): JSON key for text content. Default: "text".
        segments_key (str, optional): JSON key containing segments array.
            If None, auto-detects common keys. Default: None.
        spectrogram_config (SpectrogramConfig or dict, optional): Custom spectrogram configuration.
        waveform_config (WaveformConfig or dict, optional): Custom waveform configuration.
        regions_config (RegionsPluginConfig or dict, optional): Additional regions configuration.
            The regions from JSON will be added to any regions specified here.

    Returns:
        IPython.display.HTML: HTML object for display in Jupyter notebook.

    Raises:
        FileNotFoundError: If audio or JSON file does not exist.
        ValueError: If JSON structure is invalid or required keys are missing.

    Example::

        from wavesurfer_jupyter import display_audio_with_json

        # Simple JSON array
        display_audio_with_json('speech.wav', 'transcript.json')

        # Whisper format
        display_audio_with_json('speech.wav', 'whisper_output.json', segments_key='segments')

        # Custom key names
        display_audio_with_json(
            'speech.wav',
            'custom.json',
            start_key='begin_time',
            end_key='finish_time',
            text_key='word'
        )

        # Pre-loaded dictionary
        data = {"segments": [{"start": 0, "end": 1, "text": "hello"}]}
        display_audio_with_json('speech.wav', data, segments_key='segments')

    Note:
        Supports nested JSON structures and auto-detects common segment keys.
    """
    from wavesurfer_jupyter.parsers import parse_json_transcript

    # Parse JSON file
    json_regions = parse_json_transcript(
        json_path,
        start_key=start_key,
        end_key=end_key,
        text_key=text_key,
        segments_key=segments_key,
    )

    # Merge with existing regions if provided
    final_regions_config = _merge_regions_config(regions_config, json_regions)

    # Display with regions
    return display_audio_file(
        audio_path,
        spectrogram_config=spectrogram_config,
        waveform_config=waveform_config,
        regions_config=final_regions_config,
    )
