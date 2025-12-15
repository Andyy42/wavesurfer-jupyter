"""Tests for configuration dataclasses."""

import pytest

from wavesurfer_jupyter import SpectrogramConfig, WaveformConfig


class TestSpectrogramConfig:
    """Tests for SpectrogramConfig dataclass."""

    def test_default_values(self):
        """Test SpectrogramConfig default values."""
        config = SpectrogramConfig()

        assert config.labels is True
        assert config.height == 256
        assert config.split_channels is False
        assert config.scale == 'mel'
        assert config.frequency_max == 8000
        assert config.frequency_min == 0
        assert config.fft_samples == 1024
        assert config.noverlap == 512
        assert config.window_func == 'hann'
        assert config.color_map == 'roseus'
        assert config.gain_db == 20
        assert config.range_db == 80

    def test_custom_values(self):
        """Test SpectrogramConfig with custom values."""
        config = SpectrogramConfig(
            height=512,
            frequency_max=16000,
            fft_samples=2048,
            scale='linear',
            color_map='gray',
            window_func='hamming',
        )

        assert config.height == 512
        assert config.frequency_max == 16000
        assert config.fft_samples == 2048
        assert config.scale == 'linear'
        assert config.color_map == 'gray'
        assert config.window_func == 'hamming'

    def test_to_js_dict(self):
        """Test to_js_dict method converts snake_case to camelCase."""
        config = SpectrogramConfig(
            height=512,
            frequency_max=16000,
            fft_samples=2048,
            labels_background='rgba(255, 0, 0, 0.5)',
        )

        js_dict = config.to_js_dict()

        # Check camelCase conversion
        assert 'height' in js_dict
        assert 'frequencyMax' in js_dict
        assert 'fftSamples' in js_dict
        assert 'labelsBackground' in js_dict

        # Check values
        assert js_dict['height'] == 512
        assert js_dict['frequencyMax'] == 16000
        assert js_dict['fftSamples'] == 2048
        assert js_dict['labelsBackground'] == 'rgba(255, 0, 0, 0.5)'

    def test_all_scales(self):
        """Test all valid scale types."""
        scales = ['mel', 'linear', 'logarithmic', 'bark', 'erb']

        for scale in scales:
            config = SpectrogramConfig(scale=scale)
            assert config.scale == scale

    def test_all_window_functions(self):
        """Test all valid window functions."""
        window_funcs = [
            'hann',
            'hamming',
            'blackman',
            'bartlett',
            'cosine',
            'gauss',
            'lanczos',
            'rectangular',
            'triangular',
        ]

        for window_func in window_funcs:
            config = SpectrogramConfig(window_func=window_func)
            assert config.window_func == window_func

    def test_all_color_maps(self):
        """Test all valid color maps."""
        color_maps = ['gray', 'igray', 'roseus']

        for color_map in color_maps:
            config = SpectrogramConfig(color_map=color_map)
            assert config.color_map == color_map

    def test_all_fft_samples(self):
        """Test all valid FFT sample counts."""
        fft_samples = [512, 1024, 2048, 4096, 8192]

        for fft in fft_samples:
            config = SpectrogramConfig(fft_samples=fft)
            assert config.fft_samples == fft


class TestWaveformConfig:
    """Tests for WaveformConfig dataclass."""

    def test_default_values(self):
        """Test WaveformConfig default values."""
        config = WaveformConfig()

        assert config.height == 128
        assert config.wave_color == 'rgb(200, 0, 200)'
        assert config.progress_color == 'rgb(100, 0, 100)'
        assert config.bar_width == 2
        assert config.bar_gap == 1
        assert config.bar_radius == 2
        assert config.min_px_per_sec == 50
        assert config.responsive is True
        assert config.normalize is True

    def test_custom_values(self):
        """Test WaveformConfig with custom values."""
        config = WaveformConfig(
            height=200,
            wave_color='rgb(0, 150, 255)',
            progress_color='rgb(0, 100, 200)',
            bar_width=3,
            bar_gap=2,
            bar_radius=5,
            min_px_per_sec=100,
            responsive=False,
            normalize=False,
        )

        assert config.height == 200
        assert config.wave_color == 'rgb(0, 150, 255)'
        assert config.progress_color == 'rgb(0, 100, 200)'
        assert config.bar_width == 3
        assert config.bar_gap == 2
        assert config.bar_radius == 5
        assert config.min_px_per_sec == 100
        assert config.responsive is False
        assert config.normalize is False

    def test_to_js_dict(self):
        """Test to_js_dict method converts snake_case to camelCase."""
        config = WaveformConfig(
            height=200,
            wave_color='rgb(0, 150, 255)',
            min_px_per_sec=100,
        )

        js_dict = config.to_js_dict()

        # Check camelCase conversion
        assert 'height' in js_dict
        assert 'waveColor' in js_dict
        assert 'progressColor' in js_dict
        assert 'minPxPerSec' in js_dict
        assert 'barWidth' in js_dict
        assert 'barGap' in js_dict
        assert 'barRadius' in js_dict

        # Check values
        assert js_dict['height'] == 200
        assert js_dict['waveColor'] == 'rgb(0, 150, 255)'
        assert js_dict['minPxPerSec'] == 100

    def test_css_color_formats(self):
        """Test different CSS color formats."""
        # RGB format
        config1 = WaveformConfig(wave_color='rgb(255, 0, 0)')
        assert config1.wave_color == 'rgb(255, 0, 0)'

        # RGBA format
        config2 = WaveformConfig(wave_color='rgba(255, 0, 0, 0.5)')
        assert config2.wave_color == 'rgba(255, 0, 0, 0.5)'

        # Hex format
        config3 = WaveformConfig(wave_color='#FF0000')
        assert config3.wave_color == '#FF0000'

        # Named color
        config4 = WaveformConfig(wave_color='red')
        assert config4.wave_color == 'red'

    def test_boolean_flags(self):
        """Test boolean configuration flags."""
        # Test responsive
        config1 = WaveformConfig(responsive=True)
        assert config1.to_js_dict()['responsive'] is True

        config2 = WaveformConfig(responsive=False)
        assert config2.to_js_dict()['responsive'] is False

        # Test normalize
        config3 = WaveformConfig(normalize=True)
        assert config3.to_js_dict()['normalize'] is True

        config4 = WaveformConfig(normalize=False)
        assert config4.to_js_dict()['normalize'] is False
