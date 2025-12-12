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
import uuid
from pathlib import Path
from typing import Optional, Union

from IPython.display import HTML, display

from wavesurfer_jupyter.config import SpectrogramConfig, WaveformConfig

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import soundfile as sf

    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False


# Source - https://stackoverflow.com/a
# Posted by gatopeich, modified by community. See post 'Timeline' for change history
# Retrieved 2025-12-12, License - CC BY-SA 4.0
def _dataclass_from_dict(klass, d):
    """Convert dictionary to dataclass instance recursively.

    Args:
        klass: The dataclass type to instantiate.
        d: Dictionary with configuration values.

    Returns:
        Instance of klass populated with values from d.
    """
    if isinstance(d, list):
        (inner,) = klass.__args__
        return [_dataclass_from_dict(inner, i) for i in d]

    try:
        fieldtypes = {f.name: f.type for f in dataclasses.fields(klass)}
        return klass(**{f: _dataclass_from_dict(fieldtypes[f], d[f]) for f in d})
    except:
        return d  # Not a dataclass field


class AudioVisualizer:
    """Interactive audio waveform and spectrogram visualizer for Jupyter notebooks.

    This class provides methods to visualize audio files or raw audio arrays with
    synchronized waveform and spectrogram displays powered by WaveSurfer.js.

    Args:
        spectrogram_config (SpectrogramConfig or dict, optional): Configuration for spectrogram display.
        waveform_config (WaveformConfig or dict, optional): Configuration for waveform display.

    Attributes:
        spectrogram_config (SpectrogramConfig): Configuration for the spectrogram display.
        waveform_config (WaveformConfig): Configuration for the waveform display.

    Example::

        from wavesurfer_jupyter import AudioVisualizer, SpectrogramConfig

        spec_config = SpectrogramConfig(height=512, frequency_max=16000)
        viz = AudioVisualizer(spectrogram_config=spec_config)
        viz.display_from_file('audio.wav')
    """

    # MIME type mappings
    _MIME_TYPES = {
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
    }

    def __init__(
        self,
        spectrogram_config: Optional[Union[SpectrogramConfig, dict]] = None,
        waveform_config: Optional[Union[WaveformConfig, dict]] = None,
    ):
        """Initialize the AudioVisualizer.

        Args:
            spectrogram_config (SpectrogramConfig or dict, optional): Spectrogram configuration.
                Can be a SpectrogramConfig instance or a dict with configuration overrides.
            waveform_config (WaveformConfig or dict, optional): Waveform configuration.
                Can be a WaveformConfig instance or a dict with configuration overrides.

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
        """
        # Initialize spectrogram config
        if spectrogram_config is None:
            self.spectrogram_config = SpectrogramConfig()
        elif isinstance(spectrogram_config, SpectrogramConfig):
            self.spectrogram_config = spectrogram_config
        elif isinstance(spectrogram_config, dict):
            # Convert dict keys from camelCase or snake_case to snake_case
            self.spectrogram_config: SpectrogramConfig = _dataclass_from_dict(SpectrogramConfig, spectrogram_config)
        else:
            raise TypeError("spectrogram_config must be SpectrogramConfig instance or dict")

        # Initialize waveform config
        if waveform_config is None:
            self.waveform_config = WaveformConfig()
        elif isinstance(waveform_config, WaveformConfig):
            self.waveform_config = waveform_config
        elif isinstance(waveform_config, dict):
            self.waveform_config: WaveformConfig = _dataclass_from_dict(WaveformConfig, waveform_config)
        else:
            raise TypeError("waveform_config must be WaveformConfig instance or dict")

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
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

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
    ) -> HTML:
        """Display waveform and spectrogram from raw audio data.

        Args:
            audio_array (np.ndarray): NumPy array containing audio samples.
                Can be 1D (mono) or 2D (multichannel, shape: [samples, channels]).
                Audio values should be in the range [-1.0, 1.0] (float) or
                appropriate integer range for the bit depth.
            sample_rate (int): Sample rate of the audio in Hz. Default: 16000.
            format (str): Audio format for encoding ('wav', 'flac', 'ogg'). Default: 'wav'.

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
        """
        if not NUMPY_AVAILABLE:
            raise ImportError("NumPy is required for display_from_array. Install it with: pip install numpy")

        if not SOUNDFILE_AVAILABLE:
            raise ImportError("soundfile is required for display_from_array. Install it with: pip install soundfile")

        # Validate array
        if not isinstance(audio_array, "np.ndarray"):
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

        return self._render_visualization(audio_data, mime_type, sample_rate)

    def _get_mime_type(self, audio_path: Path) -> str:
        """Determine MIME type from file extension."""
        suffix = audio_path.suffix.lower()
        return self._MIME_TYPES.get(suffix, "audio/mpeg")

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

    def _python_dict_to_js_object(self, config: dict) -> str:
        """Convert Python dictionary to JavaScript object notation."""
        js_str = str(config)
        js_str = js_str.replace("'", '"')
        js_str = js_str.replace("True", "true")
        js_str = js_str.replace("False", "false")
        js_str = js_str.replace("None", "null")
        return js_str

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

        # Get JavaScript-friendly dictionaries from dataclasses
        spectrogram_js_dict = self.spectrogram_config.to_js_dict()
        waveform_js_dict = self.waveform_config.to_js_dict()

        # Add sample rate if provided
        if sample_rate:
            waveform_js_dict["sampleRate"] = sample_rate

        # Convert to JS object strings
        spectrogram_js = self._python_dict_to_js_object(spectrogram_js_dict)

        # Format waveform config entries for inline JavaScript
        waveform_entries: str = ",".join([f"{k}: {self._format_js_value(v)}" for k, v in waveform_js_dict.items()])

        html_content = f'''
        <div style="margin-bottom: 10px;">
            <button id="play-{viz_id}" style="padding: 8px 16px; cursor: pointer; border: 1px solid #ccc; border-radius: 4px; background: #f5f5f5;">
                ▶ Play
            </button>
            <span id="time-{viz_id}" style="margin-left: 10px; font-family: monospace;">0:00 / 0:00</span>
        </div>
        <div id="{viz_id}" style="width: 100%; border: 1px solid #ddd; border-radius: 4px;"></div>
        
        <script type="module">
            import WaveSurfer from 'https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist/wavesurfer.esm.js';
            import Spectrogram from 'https://cdn.jsdelivr.net/npm/wavesurfer.js@7/dist/plugins/spectrogram.esm.js';
            
            // Create WaveSurfer instance
            const ws = WaveSurfer.create({{
                container: '#{viz_id}',
                {waveform_entries}
            }});
            
            // Register spectrogram plugin
            ws.registerPlugin(
                Spectrogram.create({spectrogram_js})
            );
            
            // Load audio from base64 data URL
            const audioData = 'data:{mime_type};base64,{audio_data}';
            ws.load(audioData);
            
            // Play/pause button handler
            const playButton = document.getElementById('play-{viz_id}');
            const timeDisplay = document.getElementById('time-{viz_id}');
            
            playButton.onclick = () => {{
                ws.playPause();
                playButton.textContent = ws.isPlaying() ? '⏸ Pause' : '▶ Play';
            }};
            
            // Format time helper
            const formatTime = (t) => {{
                const mins = Math.floor(t / 60);
                const secs = Math.floor(t % 60);
                return `${{mins}}:${{secs.toString().padStart(2, '0')}}`;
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
) -> HTML:
    """Display audio file with waveform and spectrogram.

    Args:
        audio_path (str or Path): Path to audio file.
        spectrogram_config (SpectrogramConfig or dict, optional): Custom spectrogram configuration.
        waveform_config (WaveformConfig or dict, optional): Custom waveform configuration.

    Returns:
        IPython.display.HTML: HTML object for display in Jupyter notebook.

    Example::

        from wavesurfer_jupyter import display_audio_file, SpectrogramConfig

        display_audio_file('speech.wav')

        # With custom config
        config = SpectrogramConfig(height=512, frequency_max=16000)
        display_audio_file('speech.wav', spectrogram_config=config)
    """
    viz = AudioVisualizer(spectrogram_config, waveform_config)
    html_obj = viz.display_from_file(audio_path)
    display(html_obj)
    return html_obj


def display_audio_array(
    audio_array: "np.ndarray",
    sample_rate: int = 16_000,
    format: str = "wav",
    spectrogram_config: Optional[Union[SpectrogramConfig, dict]] = None,
    waveform_config: Optional[Union[WaveformConfig, dict]] = None,
) -> HTML:
    """Display audio array with waveform and spectrogram.

    Args:
        audio_array (np.ndarray): NumPy array containing audio samples.
        sample_rate (int): Sample rate in Hz. Default: 16000.
        format (str): Audio format for encoding. Default: 'wav'.
        spectrogram_config (SpectrogramConfig or dict, optional): Custom spectrogram configuration.
        waveform_config (WaveformConfig or dict, optional): Custom waveform configuration.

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
    viz = AudioVisualizer(spectrogram_config, waveform_config)
    html_obj = viz.display_from_array(audio_array, sample_rate, format)
    display(html_obj)
    return html_obj
