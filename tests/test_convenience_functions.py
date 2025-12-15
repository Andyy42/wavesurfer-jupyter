"""Tests for convenience functions."""

from pathlib import Path

import numpy as np
import pytest
from IPython.display import HTML

from wavesurfer_jupyter import (
    SpectrogramConfig,
    WaveformConfig,
    display_audio_array,
    display_audio_file,
)


class TestDisplayAudioFile:
    """Tests for display_audio_file convenience function."""

    def test_display_audio_file_basic(self, sample_audio_file, output_dir):
        """Test basic display_audio_file functionality."""
        html_result = display_audio_file(sample_audio_file)

        assert isinstance(html_result, HTML)
        assert html_result.data is not None
        assert 'WaveSurfer' in html_result.data

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_file_basic.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_audio_file_with_custom_config(
        self, sample_audio_file, output_dir, custom_spectrogram_config, custom_waveform_config
    ):
        """Test display_audio_file with custom configuration."""
        html_result = display_audio_file(
            sample_audio_file,
            spectrogram_config=custom_spectrogram_config,
            waveform_config=custom_waveform_config,
        )

        assert isinstance(html_result, HTML)
        assert 'rgb(0, 150, 255)' in html_result.data

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_file_custom.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_audio_file_with_dataclass_config(self, sample_audio_file, output_dir):
        """Test display_audio_file with dataclass configuration."""
        spec_config = SpectrogramConfig(
            height=512, frequency_max=16000, fft_samples=2048, color_map='igray'
        )
        wave_config = WaveformConfig(height=200, wave_color='rgb(255, 100, 0)')

        html_result = display_audio_file(
            sample_audio_file, spectrogram_config=spec_config, waveform_config=wave_config
        )

        assert isinstance(html_result, HTML)
        assert 'rgb(255, 100, 0)' in html_result.data

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_file_dataclass.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_audio_file_with_path_string(self, sample_audio_file, output_dir):
        """Test display_audio_file with string path."""
        html_result = display_audio_file(str(sample_audio_file))

        assert isinstance(html_result, HTML)

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_file_string.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()


class TestDisplayAudioArray:
    """Tests for display_audio_array convenience function."""

    def test_display_audio_array_basic(self, sample_audio_array, output_dir):
        """Test basic display_audio_array functionality."""
        html_result = display_audio_array(sample_audio_array, sample_rate=16000)

        assert isinstance(html_result, HTML)
        assert html_result.data is not None
        assert 'WaveSurfer' in html_result.data

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_array_basic.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_audio_array_with_custom_config(
        self, sample_audio_array, output_dir, custom_spectrogram_config, custom_waveform_config
    ):
        """Test display_audio_array with custom configuration."""
        html_result = display_audio_array(
            sample_audio_array,
            sample_rate=16000,
            spectrogram_config=custom_spectrogram_config,
            waveform_config=custom_waveform_config,
        )

        assert isinstance(html_result, HTML)
        assert 'rgb(0, 150, 255)' in html_result.data

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_array_custom.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_audio_array_with_dataclass_config(self, sample_audio_array, output_dir):
        """Test display_audio_array with dataclass configuration."""
        spec_config = SpectrogramConfig(
            height=384, frequency_max=12000, scale='logarithmic', color_map='roseus'
        )
        wave_config = WaveformConfig(
            height=150, wave_color='rgb(0, 255, 128)', bar_width=3, normalize=True
        )

        html_result = display_audio_array(
            sample_audio_array,
            sample_rate=16000,
            spectrogram_config=spec_config,
            waveform_config=wave_config,
        )

        assert isinstance(html_result, HTML)
        assert 'rgb(0, 255, 128)' in html_result.data

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_array_dataclass.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_audio_array_different_formats(self, sample_audio_array, output_dir):
        """Test display_audio_array with different formats."""
        # Test with WAV
        html_wav = display_audio_array(sample_audio_array, sample_rate=16000, format='wav')
        assert isinstance(html_wav, HTML)

        output_file = output_dir / "test_convenience_display_audio_array_wav.html"
        output_file.write_text(html_wav.data)

        # Test with FLAC
        html_flac = display_audio_array(sample_audio_array, sample_rate=16000, format='flac')
        assert isinstance(html_flac, HTML)

        output_file = output_dir / "test_convenience_display_audio_array_flac.html"
        output_file.write_text(html_flac.data)

    def test_display_audio_array_complex_waveform(self, output_dir):
        """Test display_audio_array with complex waveform (multiple frequencies)."""
        # Create a complex audio signal with multiple frequencies
        sample_rate = 16000
        duration = 2.0
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

        # Mix of frequencies: 220 Hz, 440 Hz, 880 Hz
        audio = (
            0.3 * np.sin(2 * np.pi * 220 * t)
            + 0.3 * np.sin(2 * np.pi * 440 * t)
            + 0.3 * np.sin(2 * np.pi * 880 * t)
        )

        spec_config = SpectrogramConfig(
            height=512, frequency_max=2000, fft_samples=4096, scale='linear'
        )

        html_result = display_audio_array(
            audio, sample_rate=sample_rate, spectrogram_config=spec_config
        )

        assert isinstance(html_result, HTML)

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_array_complex.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()

    def test_display_audio_array_chirp_signal(self, output_dir):
        """Test display_audio_array with chirp signal (frequency sweep)."""
        pytest.importorskip("scipy")
        from scipy import signal

        # Create a chirp signal (frequency sweep from 100 Hz to 8000 Hz)
        sample_rate = 16000
        duration = 3.0
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)

        audio = signal.chirp(t, f0=100, f1=8000, t1=duration, method='linear')

        spec_config = SpectrogramConfig(
            height=512,
            frequency_max=8000,
            fft_samples=2048,
            scale='mel',
            color_map='roseus',
            window_func='hamming',
        )

        wave_config = WaveformConfig(
            height=150, wave_color='rgb(100, 200, 255)', progress_color='rgb(50, 150, 200)'
        )

        html_result = display_audio_array(
            audio, sample_rate=sample_rate, spectrogram_config=spec_config, waveform_config=wave_config
        )

        assert isinstance(html_result, HTML)

        # Save to file
        output_file = output_dir / "test_convenience_display_audio_array_chirp.html"
        output_file.write_text(html_result.data)
        assert output_file.exists()
