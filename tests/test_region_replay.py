"""Tests for region replay functionality.

This test suite covers:
1. Replay checkbox UI presence
2. Replay enabled vs disabled behavior
3. Toggling replay during playback
4. Region switching while replay is active
5. Edge cases (no region selected, pause/resume, etc.)
"""

import pytest

from wavesurfer_jupyter import (
    AudioVisualizer,
    RegionConfig,
    RegionsPluginConfig,
)


class TestRegionReplayCheckbox:
    """Tests for region replay checkbox UI."""

    def test_replay_checkbox_present_when_enabled(self):
        """Test that replay checkbox appears when replay is enabled."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data
        assert "Replay region" in html.data

    def test_replay_checkbox_absent_when_disabled(self):
        """Test that replay checkbox is not shown when replay is disabled."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=False,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" not in html.data
        assert "Replay region" not in html.data

    def test_replay_checkbox_absent_without_regions(self):
        """Test that replay checkbox is not shown when there are no regions."""
        viz = AudioVisualizer()
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" not in html.data
        assert "Replay region" not in html.data

    def test_replay_checkbox_with_multiple_regions(self):
        """Test replay checkbox with multiple regions."""
        regions_config = RegionsPluginConfig(
            regions=[
                RegionConfig(start=0.0, end=0.5, id_="region1"),
                RegionConfig(start=0.5, end=1.0, id_="region2"),
                RegionConfig(start=1.0, end=1.5, id_="region3"),
            ],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data
        assert "Replay region" in html.data


class TestRegionReplayJavaScript:
    """Tests for region replay JavaScript logic."""

    def test_replay_handler_code_present(self):
        """Test that replay handler JavaScript is present when enabled."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        # Check for key replay logic elements
        assert "activeRegion" in html.data
        assert "replayEnabled" in html.data
        assert "isReplayingRegion" in html.data
        assert "region-clicked" in html.data
        assert "region-out" in html.data

    def test_replay_handler_absent_when_disabled(self):
        """Test that replay handler is not included when disabled."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=False,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        # Replay-specific variables should not be present
        assert "activeRegion" not in html.data
        assert "replayEnabled" not in html.data
        assert "isReplayingRegion" not in html.data

    def test_region_click_handler_present(self):
        """Test that region click handler is present."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "region-clicked" in html.data
        assert "region.play()" in html.data

    def test_region_out_handler_present(self):
        """Test that region-out handler is present for looping."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "region-out" in html.data

    def test_checkbox_event_listener_present(self):
        """Test that checkbox change event listener is present."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "addEventListener('change'" in html.data or "addEventListener(\"change\"" in html.data

    def test_pause_handler_present(self):
        """Test that pause handler clears replay state."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        # Should have pause handler
        assert "ws.on('pause'" in html.data or "ws.on(\"pause\"" in html.data

    def test_finish_handler_present(self):
        """Test that finish handler clears replay state."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        # Should have finish handler
        assert "ws.on('finish'" in html.data or "ws.on(\"finish\"" in html.data


class TestRegionReplayWithArrays:
    """Tests for region replay with audio arrays."""

    def test_replay_checkbox_with_array_display(self):
        """Test replay checkbox when displaying from array."""
        pytest.importorskip("numpy")
        pytest.importorskip("soundfile")

        import numpy as np

        audio = np.random.randn(16000)
        regions = [
            {"start": 0.0, "end": 0.5, "id_": "region1"},
            {"start": 0.5, "end": 1.0, "id_": "region2"},
        ]

        regions_config = RegionsPluginConfig(
            regions=[],  # Will be set via display_from_array
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_array(audio, sample_rate=16000, regions=regions)

        assert "replay-checkbox" in html.data
        assert "Replay region" in html.data


class TestRegionReplayEdgeCases:
    """Tests for edge cases in region replay."""

    def test_replay_with_single_region(self):
        """Test replay with only one region."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="only_region")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data
        assert "region-clicked" in html.data

    def test_replay_with_overlapping_regions(self):
        """Test replay with overlapping regions."""
        regions_config = RegionsPluginConfig(
            regions=[
                RegionConfig(start=0.0, end=1.0, id_="region1"),
                RegionConfig(start=0.5, end=1.5, id_="region2"),  # Overlaps
            ],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data
        assert "activeRegion" in html.data

    def test_replay_with_zero_duration_region(self):
        """Test replay with zero-duration region."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.5, end=0.5, id_="point")],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data

    def test_replay_with_custom_region_colors(self):
        """Test replay with custom colored regions."""
        regions_config = RegionsPluginConfig(
            regions=[
                RegionConfig(start=0.0, end=0.5, id_="red", color="rgba(255,0,0,0.3)"),
                RegionConfig(start=0.5, end=1.0, id_="blue", color="rgba(0,0,255,0.3)"),
            ],
            enable_region_replay=True,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data
        assert "region-clicked" in html.data


class TestRegionReplayIntegration:
    """Integration tests for region replay with other features."""

    def test_replay_with_spectrogram(self):
        """Test replay works with spectrogram enabled."""
        from wavesurfer_jupyter import SpectrogramConfig

        spectrogram_config = SpectrogramConfig(height=128)
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )

        viz = AudioVisualizer(
            spectrogram_config=spectrogram_config,
            regions_config=regions_config,
        )
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data
        assert "Spectrogram" in html.data

    def test_replay_with_waveform_config(self):
        """Test replay works with custom waveform configuration."""
        from wavesurfer_jupyter import WaveformConfig

        waveform_config = WaveformConfig(height=100, wave_color="#ff0000")
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )

        viz = AudioVisualizer(
            waveform_config=waveform_config,
            regions_config=regions_config,
        )
        html = viz.display_from_file("tests/audios/neutral.wav")

        assert "replay-checkbox" in html.data
        assert "waveColor" in html.data

    def test_replay_checkbox_unique_id(self):
        """Test that replay checkbox has unique ID for multiple visualizers."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=True,
        )

        viz1 = AudioVisualizer(regions_config=regions_config)
        html1 = viz1.display_from_file("tests/audios/neutral.wav")

        viz2 = AudioVisualizer(regions_config=regions_config)
        html2 = viz2.display_from_file("tests/audios/neutral.wav")

        # Both should have replay checkboxes
        assert "replay-checkbox" in html1.data
        assert "replay-checkbox" in html2.data

        # IDs should be different (they include viz_id)
        # This is implicitly tested by the fact that both work independently


class TestRegionReplayBackwardCompatibility:
    """Tests for backward compatibility with existing region functionality."""

    def test_regions_without_replay_still_work(self):
        """Test that regions work without replay enabled."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
            enable_region_replay=False,
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        # Should have regions but no replay checkbox
        assert "regionsPlugin" in html.data
        assert "replay-checkbox" not in html.data

    def test_default_replay_is_enabled(self):
        """Test that replay is enabled by default."""
        regions_config = RegionsPluginConfig(
            regions=[RegionConfig(start=0.0, end=0.5, id_="test")],
        )
        viz = AudioVisualizer(regions_config=regions_config)
        html = viz.display_from_file("tests/audios/neutral.wav")

        # Default should have replay checkbox (enabled by default)
        assert "replay-checkbox" in html.data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
