"""Integration tests for regions feature."""

from pathlib import Path

import pytest

from wavesurfer_jupyter import (
    AudioVisualizer,
    RegionConfig,
    RegionsPluginConfig,
    SpectrogramConfig,
    WaveformConfig,
    display_audio_with_ctm,
    display_audio_with_json,
)
from wavesurfer_jupyter.parsers import parse_ctm

# ============================================================================
# Test AudioVisualizer Integration with Regions
# ============================================================================


class TestAudioVisualizerRegionsIntegration:
    """Tests for regions integration with AudioVisualizer."""

    def test_audio_visualizer_init_with_region_list(self, sample_regions):
        """Test AudioVisualizer initialization with region list."""
        viz = AudioVisualizer(regions_config=sample_regions)

        assert viz.regions_config is not None
        assert viz.regions_config.regions is not None
        assert len(viz.regions_config.regions) == 3

    def test_audio_visualizer_init_with_regions_config(self, sample_regions):
        """Test AudioVisualizer initialization with RegionsPluginConfig."""
        regions_config = RegionsPluginConfig(regions=sample_regions)
        viz = AudioVisualizer(regions_config=regions_config)

        assert viz.regions_config.regions is not None
        assert len(viz.regions_config.regions) == 3

    def test_audio_visualizer_init_with_regions_dict(self, sample_regions):
        """Test AudioVisualizer initialization with regions dict."""
        regions_dict = {
            "regions": [
                {"start": 0.0, "end": 0.5, "content": "hello"},
                {"start": 0.5, "end": 1.0, "content": "world"},
            ]
        }
        viz = AudioVisualizer(regions_config=regions_dict)

        assert viz.regions_config.regions is not None
        assert len(viz.regions_config.regions) == 2

    def test_audio_visualizer_init_invalid_regions_config(self):
        """Test AudioVisualizer with invalid regions config type."""
        with pytest.raises(TypeError):
            AudioVisualizer(regions_config="invalid")

    def test_audio_visualizer_display_with_regions(self, sample_audio_file, sample_regions, output_dir):
        """Test display_from_file with regions."""
        viz = AudioVisualizer(regions_config=sample_regions)
        html_result = viz.display_from_file(sample_audio_file)

        assert "regions" in html_result.data.lower() or "hello" in html_result.data
        # Should contain region import
        assert "regions.esm.js" in html_result.data

        # Save output
        output_file = output_dir / "test_audio_visualizer_with_regions.html"
        output_file.write_text(html_result.data)

    def test_audio_visualizer_display_empty_regions(self, sample_audio_file, output_dir):
        """Test display_from_file with empty regions list."""
        viz = AudioVisualizer(regions_config=[])
        html_result = viz.display_from_file(sample_audio_file)

        # Should not include regions plugin if list is empty
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_audio_visualizer_empty_regions.html"
        output_file.write_text(html_result.data)

    def test_audio_visualizer_display_none_regions(self, sample_audio_file, output_dir):
        """Test display_from_file with None regions."""
        viz = AudioVisualizer(regions_config=None)
        html_result = viz.display_from_file(sample_audio_file)

        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_audio_visualizer_none_regions.html"
        output_file.write_text(html_result.data)

    def test_audio_visualizer_color_assignment(self, sample_regions, sample_audio_file, output_dir):
        """Test that colors are auto-assigned to regions without colors."""
        viz = AudioVisualizer(regions_config=sample_regions)
        html_result = viz.display_from_file(sample_audio_file)

        # Should contain rgba color values from default palette
        assert "rgba" in html_result.data

        # Save output
        output_file = output_dir / "test_audio_visualizer_color_assignment.html"
        output_file.write_text(html_result.data)

    def test_audio_visualizer_preserve_custom_colors(self, sample_regions_with_colors, sample_audio_file, output_dir):
        """Test that custom colors are preserved."""
        viz = AudioVisualizer(regions_config=sample_regions_with_colors)
        html_result = viz.display_from_file(sample_audio_file)

        # Should preserve custom colors
        assert "rgba(255, 0, 0, 0.3)" in html_result.data
        assert "rgba(0, 255, 0, 0.3)" in html_result.data
        assert "rgba(0, 0, 255, 0.3)" in html_result.data

        # Save output
        output_file = output_dir / "test_audio_visualizer_custom_colors.html"
        output_file.write_text(html_result.data)

    def test_audio_visualizer_regions_with_spectrogram_and_waveform(
        self, sample_regions, sample_audio_file, output_dir
    ):
        """Test regions work with spectrogram and waveform."""
        spec_config = SpectrogramConfig(height=512)
        wave_config = WaveformConfig(wave_color="rgb(0, 150, 255)")

        viz = AudioVisualizer(
            spectrogram_config=spec_config,
            waveform_config=wave_config,
            regions_config=sample_regions,
        )
        html_result = viz.display_from_file(sample_audio_file)

        assert "WaveSurfer" in html_result.data
        assert "Spectrogram" in html_result.data
        assert "regions.esm.js" in html_result.data

        # Save output
        output_file = output_dir / "test_audio_visualizer_regions_with_all.html"
        output_file.write_text(html_result.data)


# ============================================================================
# Test Convenience Functions
# ============================================================================


class TestDisplayAudioWithCTM:
    """Tests for display_audio_with_ctm convenience function."""

    def test_display_audio_with_ctm_basic(self, sample_audio_file, sample_ctm_file, output_dir):
        """Test basic display_audio_with_ctm functionality."""
        html_result = display_audio_with_ctm(sample_audio_file, sample_ctm_file)

        assert html_result is not None
        assert "WaveSurfer" in html_result.data
        assert "regions" in html_result.data.lower() or "hello" in html_result.data

        # Save output
        output_file = output_dir / "test_display_audio_with_ctm_basic.html"
        output_file.write_text(html_result.data)

    def test_display_audio_with_ctm_file_id_filter(self, sample_audio_file, sample_ctm_file, output_dir):
        """Test display_audio_with_ctm with file ID filter."""
        html_result = display_audio_with_ctm(
            sample_audio_file, sample_ctm_file, file_id="file1"
        )

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_display_audio_with_ctm_file_id.html"
        output_file.write_text(html_result.data)

    def test_display_audio_with_ctm_confidence_threshold(self, sample_audio_file, sample_ctm_file, output_dir):
        """Test display_audio_with_ctm with confidence threshold."""
        html_result = display_audio_with_ctm(
            sample_audio_file, sample_ctm_file, confidence_threshold=0.9
        )

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_display_audio_with_ctm_confidence.html"
        output_file.write_text(html_result.data)


class TestDisplayAudioWithJSON:
    """Tests for display_audio_with_json convenience function."""

    def test_display_audio_with_json_simple_array(self, sample_audio_file, sample_json_simple_array, output_dir):
        """Test display_audio_with_json with simple array format."""
        html_result = display_audio_with_json(sample_audio_file, sample_json_simple_array)

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_display_audio_with_json_simple.html"
        output_file.write_text(html_result.data)

    def test_display_audio_with_json_segments_wrapper(
        self, sample_audio_file, sample_json_segments_wrapper, output_dir
    ):
        """Test display_audio_with_json with segments wrapper."""
        html_result = display_audio_with_json(
            sample_audio_file, sample_json_segments_wrapper
        )

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_display_audio_with_json_segments.html"
        output_file.write_text(html_result.data)

    def test_display_audio_with_json_custom_keys(self, sample_audio_file, sample_json_custom_keys, output_dir):
        """Test display_audio_with_json with custom key names."""
        html_result = display_audio_with_json(
            sample_audio_file,
            sample_json_custom_keys,
            start_key="begin",
            end_key="finish",
            text_key="word",
        )

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_display_audio_with_json_custom_keys.html"
        output_file.write_text(html_result.data)

    def test_display_audio_with_json_dict_input(self, sample_audio_file, output_dir):
        """Test display_audio_with_json with pre-loaded dict."""
        data = {
            "segments": [
                {"start": 0.0, "end": 0.5, "text": "hello"},
                {"start": 0.5, "end": 1.0, "text": "world"},
            ]
        }
        html_result = display_audio_with_json(sample_audio_file, data, segments_key="segments")

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_display_audio_with_json_dict.html"
        output_file.write_text(html_result.data)


# ============================================================================
# Test Region Merging
# ============================================================================


class TestRegionMerging:
    """Tests for region merging in convenience functions."""

    def test_display_audio_with_ctm_merge_with_existing_regions(
        self, sample_audio_file, sample_ctm_file, output_dir
    ):
        """Test that CTM regions are merged with existing regions."""
        existing_regions = RegionsPluginConfig(
            regions=[
                RegionConfig(start=0.0, end=0.1, content="prefix"),
            ]
        )

        html_result = display_audio_with_ctm(
            sample_audio_file, sample_ctm_file, regions_config=existing_regions
        )

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_region_merging_ctm.html"
        output_file.write_text(html_result.data)

    def test_display_audio_with_json_merge_with_existing_regions(
        self, sample_audio_file, sample_json_simple_array, output_dir
    ):
        """Test that JSON regions are merged with existing regions."""
        existing_regions = RegionsPluginConfig(
            regions=[
                RegionConfig(start=0.0, end=0.1, content="prefix"),
            ]
        )

        html_result = display_audio_with_json(
            sample_audio_file,
            sample_json_simple_array,
            regions_config=existing_regions,
        )

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "test_region_merging_json.html"
        output_file.write_text(html_result.data)


# ============================================================================
# Test Real Audio File with CTM
# ============================================================================


class TestNeutralWavWithCTM:
    """Tests for neutral.wav audio file with its CTM transcript."""

    @pytest.fixture
    def neutral_wav_path(self):
        """Path to neutral.wav test file."""
        return Path(__file__).parent / "audios" / "neutral.wav"

    @pytest.fixture
    def neutral_ctm_path(self):
        """Path to neutral.ctm test file."""
        return Path(__file__).parent / "audios" / "neutral.ctm"

    def test_neutral_wav_exists(self, neutral_wav_path):
        """Test that neutral.wav file exists."""
        assert neutral_wav_path.exists(), f"neutral.wav not found at {neutral_wav_path}"

    def test_neutral_ctm_exists(self, neutral_ctm_path):
        """Test that neutral.ctm file exists."""
        assert neutral_ctm_path.exists(), f"neutral.ctm not found at {neutral_ctm_path}"

    def test_parse_neutral_ctm(self, neutral_ctm_path):
        """Test parsing the neutral.ctm file."""
        regions = parse_ctm(neutral_ctm_path)

        assert len(regions) > 0, "neutral.ctm should contain at least one region"

        # Check the "fright" word region
        fright_region = regions[0]
        region_start = 0.5
        region_length = 0.4
        assert fright_region.content == "fright"
        assert fright_region.start == region_start
        assert fright_region.end == pytest.approx(region_start + region_length)

    def test_display_neutral_wav_with_ctm(self, neutral_wav_path, neutral_ctm_path, output_dir):
        """Test displaying neutral.wav with its CTM transcript."""
        html_result = display_audio_with_ctm(neutral_wav_path, neutral_ctm_path)

        assert html_result is not None
        assert "WaveSurfer" in html_result.data
        assert "fright" in html_result.data

        # Save output for manual inspection
        output_file = output_dir / "neutral_wav_with_ctm.html"
        output_file.write_text(html_result.data)

    def test_display_neutral_wav_with_custom_region_config(self, neutral_wav_path, neutral_ctm_path, output_dir):
        """Test displaying neutral.wav with custom region styling."""
        from wavesurfer_jupyter import AudioVisualizer

        # Parse CTM
        regions = parse_ctm(neutral_ctm_path)

        # Customize region appearance with white text
        for region in regions:
            region.text_color = 'white'
            region.font_size = '14px'
            region.font_family = 'Arial, sans-serif'
            region.color = 'rgba(0, 120, 215, 0.4)'  # Blue background

        # Create visualizer with custom config
        regions_config = RegionsPluginConfig(regions=regions, enable_region_replay=True)
        viz = AudioVisualizer(regions_config=regions_config)
        html_result = viz.display_from_file(neutral_wav_path)

        assert html_result is not None
        assert "WaveSurfer" in html_result.data
        assert "white" in html_result.data  # text color should be in output

        # Save output
        output_file = output_dir / "neutral_wav_custom_styling.html"
        output_file.write_text(html_result.data)

    def test_display_neutral_wav_array_with_regions(self, neutral_wav_path, neutral_ctm_path, output_dir):
        """Test displaying neutral.wav as array with region annotations."""
        import soundfile as sf

        # Load audio as array
        audio_array, sample_rate = sf.read(neutral_wav_path)

        # Parse CTM to get regions
        regions = parse_ctm(neutral_ctm_path)

        # Create visualizer and display with regions
        viz = AudioVisualizer()
        html_result = viz.display_from_array(audio_array, sample_rate=sample_rate, regions=regions)

        assert html_result is not None
        assert "WaveSurfer" in html_result.data
        assert "fright" in html_result.data

        # Save output
        output_file = output_dir / "neutral_wav_array_with_regions.html"
        output_file.write_text(html_result.data)

    def test_display_neutral_wav_with_simple_regions_list(self, neutral_wav_path, output_dir):
        """Test displaying neutral.wav with a simple list of region dicts."""
        import soundfile as sf

        # Load audio as array
        audio_array, sample_rate = sf.read(neutral_wav_path)

        # Define regions as simple dicts
        regions = [
            {'start': 0.5, 'end': 1.4, 'content': 'fright'},
        ]

        # Display with regions
        viz = AudioVisualizer()
        html_result = viz.display_from_array(audio_array, sample_rate=sample_rate, regions=regions)

        assert html_result is not None
        assert "WaveSurfer" in html_result.data

        # Save output
        output_file = output_dir / "neutral_wav_simple_regions.html"
        output_file.write_text(html_result.data)
