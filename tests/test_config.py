"""Tests for configuration dataclasses."""


from wavesurfer_jupyter import (
    RegionConfig,
    RegionsPluginConfig,
    SpectrogramConfig,
    TimelineConfig,
    WaveformConfig,
)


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
        assert config.scrollable is False
        assert config.auto_scroll is True
        assert config.zoom_level is None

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
            scrollable=True,
            auto_scroll=False,
            zoom_level=200,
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
        assert config.scrollable is True
        assert config.auto_scroll is False
        assert config.zoom_level == 200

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

        # Scrollable config should NOT be in js_dict directly
        assert 'scrollable' not in js_dict
        assert 'zoomLevel' not in js_dict
        assert 'zoom_level' not in js_dict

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


class TestTimelineConfig:
    """Tests for TimelineConfig dataclass."""

    def test_default_values(self):
        """Test TimelineConfig default values."""
        config = TimelineConfig()

        assert config.height == 20
        assert config.time_interval == 1
        assert config.primary_label_interval == 5
        assert config.secondary_label_interval == 1
        assert config.primary_color == 'rgba(0, 0, 0, 0.5)'
        assert config.secondary_color == 'rgba(0, 0, 0, 0.25)'
        assert config.primary_font_color == 'rgba(0, 0, 0, 0.8)'
        assert config.secondary_font_color == 'rgba(0, 0, 0, 0.6)'
        assert config.font_family == 'Arial'
        assert config.font_size == '10px'
        assert config.notch_percent_height == 50

    def test_custom_values(self):
        """Test TimelineConfig with custom values."""
        config = TimelineConfig(
            height=30,
            primary_color='red',
            notch_percent_height=50
        )

        assert config.height == 30
        assert config.primary_color == 'red'
        assert config.notch_percent_height == 50

    def test_to_js_dict(self):
        """Test to_js_dict conversion."""
        config = TimelineConfig(
            height=30,
            primary_font_color='blue',
            notch_percent_height=80
        )
        js_dict = config.to_js_dict()

        assert js_dict['height'] == 30
        assert js_dict['primaryFontColor'] == 'blue'
        assert js_dict['notchPercentHeight'] == 80


class TestRegionConfig:
    """Tests for RegionConfig dataclass."""

    def test_basic_creation(self):
        """Test basic RegionConfig creation."""
        region = RegionConfig(start=0.0, end=1.0, content="test")
        assert region.start == 0.0
        assert region.end == 1.0
        assert region.content == "test"
        assert region.color is None
        assert region.drag is False
        assert region.resize is False
        assert region.channel_idx is None
        assert region.id_ is None

    def test_all_parameters(self):
        """Test RegionConfig with all parameters specified."""
        region = RegionConfig(
            start=0.5,
            end=1.5,
            content="test",
            color="rgba(255, 0, 0, 0.3)",
            drag=True,
            resize=True,
            channel_idx=1,
            id_="region-1",
        )
        assert region.start == 0.5
        assert region.end == 1.5
        assert region.content == "test"
        assert region.color == "rgba(255, 0, 0, 0.3)"
        assert region.drag is True
        assert region.resize is True
        assert region.channel_idx == 1
        assert region.id_ == "region-1"

    def test_optional_content(self):
        """Test RegionConfig without content."""
        region = RegionConfig(start=0.0, end=1.0)
        assert region.content is None
        assert region.start == 0.0
        assert region.end == 1.0

    def test_to_js_dict_with_all_fields(self):
        """Test to_js_dict with all fields."""
        region = RegionConfig(
            start=0.5,
            end=1.5,
            content="test",
            color="rgba(255, 0, 0, 0.3)",
            drag=True,
            resize=True,
            channel_idx=1,
            id_="region-1",
        )
        js_dict = region.to_js_dict()

        assert js_dict["start"] == 0.5
        assert js_dict["end"] == 1.5
        assert js_dict["content"] == "test"
        assert js_dict["color"] == "rgba(255, 0, 0, 0.3)"
        assert js_dict["drag"] is True
        assert js_dict["resize"] is True
        assert js_dict["channelIdx"] == 1  # snake_case to camelCase
        assert js_dict["id"] == "region-1"

    def test_to_js_dict_excludes_none_values(self):
        """Test that to_js_dict excludes None values."""
        region = RegionConfig(start=0.0, end=1.0, content="test")
        js_dict = region.to_js_dict()

        # None values should be excluded
        assert "color" not in js_dict
        assert "channel_idx" not in js_dict
        assert "id" not in js_dict
        assert "channelIdx" not in js_dict

        # Required values should be present
        assert "start" in js_dict
        assert "end" in js_dict
        assert "content" in js_dict

    def test_to_js_dict_camel_case_conversion(self):
        """Test camelCase conversion for channel_idx."""
        region = RegionConfig(start=0.0, end=1.0, channel_idx=2)
        js_dict = region.to_js_dict()

        assert "channelIdx" in js_dict
        assert js_dict["channelIdx"] == 2
        assert "channel_idx" not in js_dict

    def test_to_js_dict_with_html_content(self):
        """Test to_js_dict with HTML content."""
        region = RegionConfig(
            start=0.0,
            end=1.0,
            content="<script>alert('xss')</script>",
        )
        js_dict = region.to_js_dict()
        # Content should be returned as-is (it should be sanitized during parsing)
        assert js_dict["content"] == "<script>alert('xss')</script>"


class TestRegionsPluginConfig:
    """Tests for RegionsPluginConfig dataclass."""

    def test_default_values(self):
        """Test RegionsPluginConfig default values."""
        config = RegionsPluginConfig()
        assert config.regions is None
        assert config.min_length is None
        assert config.max_length is None
        assert config.drag_selection is False

    def test_with_regions(self, sample_regions):
        """Test RegionsPluginConfig with regions list."""
        config = RegionsPluginConfig(regions=sample_regions)
        assert config.regions is not None
        assert len(config.regions) == 3
        assert config.regions[0].content == "hello"

    def test_with_all_parameters(self, sample_regions):
        """Test RegionsPluginConfig with all parameters."""
        config = RegionsPluginConfig(
            regions=sample_regions,
            min_length=0.1,
            max_length=5.0,
            drag_selection=True,
        )
        assert config.regions is not None
        assert config.min_length == 0.1
        assert config.max_length == 5.0
        assert config.drag_selection is True

    def test_to_js_dict_empty(self):
        """Test to_js_dict for empty config."""
        config = RegionsPluginConfig()
        js_dict = config.to_js_dict()

        # Should exclude None values and drag_selection=False
        assert "regions" not in js_dict
        assert "minLength" not in js_dict
        assert "maxLength" not in js_dict
        assert "dragSelection" not in js_dict

    def test_to_js_dict_with_values(self, sample_regions):
        """Test to_js_dict with values."""
        config = RegionsPluginConfig(
            regions=sample_regions,
            min_length=0.1,
            max_length=5.0,
            drag_selection=True,
        )
        js_dict = config.to_js_dict()

        # regions should not be in plugin config (added separately)
        assert "regions" not in js_dict

        # Other fields should have camelCase
        assert js_dict["minLength"] == 0.1
        assert js_dict["maxLength"] == 5.0
        assert js_dict["dragSelection"] is True

    def test_to_js_dict_excludes_regions(self, sample_regions):
        """Test that to_js_dict excludes regions list."""
        config = RegionsPluginConfig(regions=sample_regions)
        js_dict = config.to_js_dict()

        # regions should be excluded from plugin config
        assert "regions" not in js_dict
        # enable_region_replay=True is included by default (it's True)
        assert isinstance(js_dict["enableRegionReplay"], bool)
        assert js_dict["enableRegionReplay"] is True

    def test_to_js_dict_camel_case_conversion(self, sample_regions):
        """Test camelCase conversion for parameter names."""
        config = RegionsPluginConfig(
            regions=sample_regions,
            min_length=0.2,
            max_length=10.0,
            drag_selection=True,
        )
        js_dict = config.to_js_dict()

        assert "minLength" in js_dict
        assert "maxLength" in js_dict
        assert "dragSelection" in js_dict
        assert "min_length" not in js_dict
        assert "max_length" not in js_dict
        assert "drag_selection" not in js_dict
