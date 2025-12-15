"""Tests for AudioVisualizer class."""

from pathlib import Path

import numpy as np
import pytest
from IPython.display import HTML

from wavesurfer_jupyter import (
    AudioVisualizer,
    SpectrogramConfig,
    TimelineConfig,
    WaveformConfig,
)


class TestAudioVisualizerInit:
    """Tests for AudioVisualizer initialization."""

    def test_init_default_config(self):
        """Test initialization with default configuration."""
        viz = AudioVisualizer()

        assert isinstance(viz.spectrogram_config, SpectrogramConfig)
        assert isinstance(viz.waveform_config, WaveformConfig)
        assert viz.spectrogram_config.height == 256
        assert viz.waveform_config.height == 128

    def test_init_with_dataclass_config(self):
        """Test initialization with dataclass configuration."""
        spec_config = SpectrogramConfig(height=512, frequency_max=16000)
        wave_config = WaveformConfig(height=200, wave_color='rgb(0, 150, 255)')

        viz = AudioVisualizer(spec_config, wave_config)

        assert viz.spectrogram_config.height == 512
        assert viz.spectrogram_config.frequency_max == 16000
        assert viz.waveform_config.height == 200
        assert viz.waveform_config.wave_color == 'rgb(0, 150, 255)'

    def test_init_with_dict_config(self, custom_spectrogram_config, custom_waveform_config):
        """Test initialization with dictionary configuration."""
        viz = AudioVisualizer(custom_spectrogram_config, custom_waveform_config)

        assert viz.spectrogram_config.height == 512
        assert viz.spectrogram_config.frequency_max == 16000
        assert viz.waveform_config.height == 200
        assert viz.waveform_config.wave_color == 'rgb(0, 150, 255)'

    def test_init_with_invalid_config_type(self):
        """Test initialization with invalid configuration type."""
        with pytest.raises(TypeError):
            AudioVisualizer(spectrogram_config="invalid")

        with pytest.raises(TypeError):
            AudioVisualizer(waveform_config=123)


class TestAudioVisualizerDisplayFromFile:
    """Tests for display_from_file method."""

    def test_display_from_file_basic(self, sample_audio_file, output_dir):
        """Test basic display from file functionality."""
        viz = AudioVisualizer()
        html_result = viz.display_from_file(sample_audio_file)

        # Verify HTML object is returned
        assert isinstance(html_result, HTML)
        assert html_result.data is not None
        assert len(html_result.data) > 0

        # Verify HTML content contains expected elements
        assert 'WaveSurfer' in html_result.data
        assert 'Spectrogram' in html_result.data
        assert 'waveform-' in html_result.data  # Check for unique ID

        # Save to file
        output_file = output_dir / "test_display_from_file_basic.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_from_file_with_custom_config(
        self, sample_audio_file, output_dir, custom_spectrogram_config, custom_waveform_config
    ):
        """Test display from file with custom configuration."""
        viz = AudioVisualizer(custom_spectrogram_config, custom_waveform_config)
        html_result = viz.display_from_file(sample_audio_file)

        assert isinstance(html_result, HTML)

        # Verify custom config values are in HTML
        assert 'height: 512' in html_result.data or '"height": 512' in html_result.data
        assert 'rgb(0, 150, 255)' in html_result.data

        # Save to file
        output_file = output_dir / "test_display_from_file_custom_config.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_from_file_nonexistent(self):
        """Test display from file with nonexistent file."""
        viz = AudioVisualizer()

        with pytest.raises(FileNotFoundError):
            viz.display_from_file("nonexistent_file.wav")

    def test_display_from_file_with_path_object(self, sample_audio_file, output_dir):
        """Test display from file with Path object."""
        viz = AudioVisualizer()
        html_result = viz.display_from_file(Path(sample_audio_file))

        assert isinstance(html_result, HTML)

        # Save to file
        output_file = output_dir / "test_display_from_file_path_object.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_from_real_audio_file(self, real_audio_file, output_dir):
        """Test display with real neutral.wav audio file."""
        # Create visualizer with custom config for better visualization of real audio
        spec_config = SpectrogramConfig(
            height=256,
            frequency_max=8000,
            fft_samples=512,
            color_map='roseus',
        )
        wave_config = WaveformConfig(
            height=150,
            wave_color='#4A90E2',
            progress_color='#2ECC71',
        )
        viz = AudioVisualizer(spec_config, wave_config)

        # Display the real audio file
        html_result = viz.display_from_file(real_audio_file)

        # Verify HTML object is returned
        assert isinstance(html_result, HTML)
        assert html_result.data is not None
        assert len(html_result.data) > 0

        # Verify HTML content contains expected elements
        assert 'WaveSurfer' in html_result.data
        assert 'Spectrogram' in html_result.data
        assert 'waveform-' in html_result.data

        # Verify custom config is applied
        assert 'roseus' in html_result.data
        assert '#4A90E2' in html_result.data

        # Save to file for visual inspection
        output_file = output_dir / "test_real_audio_neutral.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()


class TestAudioVisualizerDisplayFromArray:
    """Tests for display_from_array method."""

    def test_display_from_array_basic(self, sample_audio_array, output_dir):
        """Test basic display from array functionality."""
        viz = AudioVisualizer()
        html_result = viz.display_from_array(sample_audio_array, sample_rate=16000)

        # Verify HTML object is returned
        assert isinstance(html_result, HTML)
        assert html_result.data is not None
        assert len(html_result.data) > 0

        # Verify HTML content contains expected elements
        assert 'WaveSurfer' in html_result.data
        assert 'Spectrogram' in html_result.data

        # Save to file
        output_file = output_dir / "test_display_from_array_basic.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_from_array_with_custom_config(
        self, sample_audio_array, output_dir, custom_spectrogram_config, custom_waveform_config
    ):
        """Test display from array with custom configuration."""
        viz = AudioVisualizer(custom_spectrogram_config, custom_waveform_config)
        html_result = viz.display_from_array(sample_audio_array, sample_rate=16000)

        assert isinstance(html_result, HTML)

        # Verify custom config values are in HTML
        assert 'rgb(0, 150, 255)' in html_result.data

        # Save to file
        output_file = output_dir / "test_display_from_array_custom_config.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_from_array_different_sample_rates(self, output_dir):
        """Test display from array with different sample rates."""
        viz = AudioVisualizer()

        # Test with 8kHz
        audio_8k = np.random.randn(8000)
        html_8k = viz.display_from_array(audio_8k, sample_rate=8000)
        assert isinstance(html_8k, HTML)

        output_file = output_dir / "test_display_from_array_8khz.html"
        output_file.write_text(html_8k.data)

        # Test with 44.1kHz
        audio_44k = np.random.randn(44100)
        html_44k = viz.display_from_array(audio_44k, sample_rate=44100)
        assert isinstance(html_44k, HTML)

        output_file = output_dir / "test_display_from_array_44khz.html"
        output_file.write_text(html_44k.data)

    def test_display_from_array_different_formats(self, sample_audio_array, output_dir):
        """Test display from array with different audio formats."""
        viz = AudioVisualizer()

        # Test WAV format
        html_wav = viz.display_from_array(sample_audio_array, sample_rate=16000, format='wav')
        assert isinstance(html_wav, HTML)

        output_file = output_dir / "test_display_from_array_wav.html"
        output_file.write_text(html_wav.data)

        # Test FLAC format
        html_flac = viz.display_from_array(sample_audio_array, sample_rate=16000, format='flac')
        assert isinstance(html_flac, HTML)

        output_file = output_dir / "test_display_from_array_flac.html"
        output_file.write_text(html_flac.data)

    def test_display_from_array_stereo(self, output_dir):
        """Test display from array with stereo audio."""
        viz = AudioVisualizer()

        # Create stereo audio (2 channels)
        duration = 1.0
        sample_rate = 16000
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

        # Left channel: 440 Hz
        left = 0.5 * np.sin(2 * np.pi * 440 * t)
        # Right channel: 880 Hz
        right = 0.5 * np.sin(2 * np.pi * 880 * t)

        stereo = np.column_stack([left, right])

        html_result = viz.display_from_array(stereo, sample_rate=16000)
        assert isinstance(html_result, HTML)

        output_file = output_dir / "test_display_from_array_stereo.html"
        output_file.write_text(html_result.data)

    def test_display_from_array_invalid_array(self):
        """Test display from array with invalid array."""
        viz = AudioVisualizer()

        # Test with 3D array (invalid)
        with pytest.raises(ValueError):
            invalid_array = np.random.randn(10, 10, 10)
            viz.display_from_array(invalid_array, sample_rate=16000)

    def test_display_from_array_invalid_format(self, sample_audio_array):
        """Test display from array with unsupported format."""
        viz = AudioVisualizer()

        with pytest.raises(ValueError):
            viz.display_from_array(sample_audio_array, sample_rate=16000, format='mp3')


class TestAudioVisualizerHTMLContent:
    """Tests for HTML content generation."""

    def test_html_contains_play_button(self, sample_audio_file):
        """Test that HTML contains play button."""
        viz = AudioVisualizer()
        html_result = viz.display_from_file(sample_audio_file)

        assert 'play-' in html_result.data.lower()
        assert 'button' in html_result.data.lower()

    def test_html_contains_time_display(self, sample_audio_file):
        """Test that HTML contains time display."""
        viz = AudioVisualizer()
        html_result = viz.display_from_file(sample_audio_file)

        assert 'time-' in html_result.data.lower()

    def test_html_unique_ids(self, sample_audio_file):
        """Test that each visualization has unique IDs."""
        viz = AudioVisualizer()

        html1 = viz.display_from_file(sample_audio_file)
        html2 = viz.display_from_file(sample_audio_file)

        # Extract waveform IDs
        import re
        ids1 = re.findall(r'waveform-[a-f0-9]+', html1.data)
        ids2 = re.findall(r'waveform-[a-f0-9]+', html2.data)

        # IDs should be different between two calls
        assert ids1[0] != ids2[0]


class TestScrollableAudio:
    """Tests for scrollable audio and timeline features."""

    def test_init_scrollable_default(self):
        """Test default scrollable settings."""
        viz = AudioVisualizer()
        assert viz.waveform_config.scrollable is False
        assert viz.timeline_config is not None
        assert isinstance(viz.timeline_config, TimelineConfig)

    def test_init_scrollable_enabled(self):
        """Test scrollable enabled."""
        wave_config = WaveformConfig(scrollable=True, zoom_level=100)
        viz = AudioVisualizer(waveform_config=wave_config)
        assert viz.waveform_config.scrollable is True
        assert viz.waveform_config.zoom_level == 100

    def test_init_with_timeline_config(self):
        """Test initialization with timeline config."""
        timeline_config = TimelineConfig(height=30, primary_color='red')
        viz = AudioVisualizer(timeline_config=timeline_config)

        assert viz.timeline_config.height == 30
        assert viz.timeline_config.primary_color == 'red'

    def test_html_contains_scrollable_elements(self, sample_audio_file):
        """Test that HTML contains scrollable elements when enabled."""
        wave_config = WaveformConfig(scrollable=True, min_px_per_sec=50)
        timeline_config = TimelineConfig(height=25)

        viz = AudioVisualizer(
            waveform_config=wave_config,
            timeline_config=timeline_config
        )

        html_result = viz.display_from_file(sample_audio_file)

        # Check for zoom slider
        assert 'input type="range"' in html_result.data
        assert 'id="zoom-' in html_result.data

        # Check for timeline plugin usage
        assert 'wavesurfer.js@7/dist/plugins/timeline.esm.js' in html_result.data
        assert 'ws.registerPlugin(Timeline.create' in html_result.data

        # Check for minPxPerSec
        assert '"minPxPerSec": 50' in html_result.data or 'minPxPerSec: 50' in html_result.data

        # Save to file
        output_file = Path("./tests/output") / "test_html_contains_scrollable_elements.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_html_no_scrollable_elements_when_disabled(self, sample_audio_file):
        """Test that HTML does NOT contain scrollable elements when disabled."""
        wave_config = WaveformConfig(scrollable=False)

        viz = AudioVisualizer(waveform_config=wave_config)

        html_result = viz.display_from_file(sample_audio_file)

        # Should NOT have timeline container
        assert '-timeline"' not in html_result.data

        # Should NOT have zoom slider
        assert 'id="zoom-' not in html_result.data

        # Should NOT have timeline import
        assert 'plugins/timeline.esm.js' not in html_result.data

    def test_zoom_control_configuration(self, sample_audio_file):
        """Test zoom control matches configuration."""
        wave_config = WaveformConfig(
            scrollable=True,
            min_px_per_sec=20,
            zoom_level=60
        )

        viz = AudioVisualizer(waveform_config=wave_config)
        html_result = viz.display_from_file(sample_audio_file)

        # Check slider attributes
        # min should be min_px_per_sec (20)
        assert 'min="20"' in html_result.data
        # value should be zoom_level (60)
        assert 'value="60"' in html_result.data
