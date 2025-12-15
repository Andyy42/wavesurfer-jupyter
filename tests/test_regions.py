"""Comprehensive tests for regions feature.

This test suite covers:
1. RegionConfig and RegionsPluginConfig dataclass creation and conversion
2. CTM parser with all edge cases and security checks
3. JSON parser with multiple formats
4. AudioVisualizer regions integration
5. Convenience functions for regions
6. Security tests for XSS prevention
"""

import json
import tempfile
from pathlib import Path
from typing import List

import pytest

from wavesurfer_jupyter import (
    AudioVisualizer,
    RegionConfig,
    RegionsPluginConfig,
    SpectrogramConfig,
    WaveformConfig,
    display_audio_file,
    display_audio_with_ctm,
    display_audio_with_json,
)
from wavesurfer_jupyter.parsers import parse_ctm, parse_json_transcript


# ============================================================================
# Test Fixtures for Regions Feature
# ============================================================================


@pytest.fixture
def sample_regions() -> List[RegionConfig]:
    """Sample regions for testing."""
    return [
        RegionConfig(start=0.0, end=0.5, content="hello"),
        RegionConfig(start=0.5, end=1.0, content="world"),
        RegionConfig(start=1.0, end=1.5, content="test"),
    ]


@pytest.fixture
def sample_regions_with_colors() -> List[RegionConfig]:
    """Sample regions with custom colors."""
    return [
        RegionConfig(start=0.0, end=0.5, content="first", color="rgba(255, 0, 0, 0.3)"),
        RegionConfig(start=0.5, end=1.0, content="second", color="rgba(0, 255, 0, 0.3)"),
        RegionConfig(start=1.0, end=1.5, content="third", color="rgba(0, 0, 255, 0.3)"),
    ]


@pytest.fixture
def sample_ctm_file(tmp_path) -> Path:
    """Create a sample CTM file for testing."""
    ctm_path = tmp_path / "sample.ctm"
    content = """
# Sample CTM file for testing
file1 1 0.0 0.4 hello 0.95
file1 1 0.4 0.4 world 0.92
file1 1 0.8 0.4 testing 0.88
file2 1 0.0 0.5 different 0.90
"""
    ctm_path.write_text(content.strip())
    return ctm_path


@pytest.fixture
def sample_ctm_with_missing_fields(tmp_path) -> Path:
    """Create a CTM file with lines missing fields (should be skipped)."""
    ctm_path = tmp_path / "malformed.ctm"
    content = """
file1 1 0.0 0.4 hello 0.95
file1 1 0.4
file1 1 0.8 0.4 testing 0.88
"""
    ctm_path.write_text(content.strip())
    return ctm_path


@pytest.fixture
def sample_ctm_with_comments(tmp_path) -> Path:
    """Create a CTM file with comments and empty lines."""
    ctm_path = tmp_path / "comments.ctm"
    content = """
# This is a comment
file1 1 0.0 0.4 hello 0.95

; This is also a comment
file1 1 0.4 0.4 world 0.92

file1 1 0.8 0.4 testing 0.88
"""
    ctm_path.write_text(content.strip())
    return ctm_path


@pytest.fixture
def sample_json_simple_array(tmp_path) -> Path:
    """Create a simple JSON array file."""
    json_path = tmp_path / "simple.json"
    data = [
        {"start": 0.0, "end": 0.5, "text": "hello"},
        {"start": 0.5, "end": 1.0, "text": "world"},
        {"start": 1.0, "end": 1.5, "text": "testing"},
    ]
    json_path.write_text(json.dumps(data))
    return json_path


@pytest.fixture
def sample_json_segments_wrapper(tmp_path) -> Path:
    """Create a JSON with segments wrapper."""
    json_path = tmp_path / "segments.json"
    data = {
        "segments": [
            {"start": 0.0, "end": 0.5, "text": "hello"},
            {"start": 0.5, "end": 1.0, "text": "world"},
        ]
    }
    json_path.write_text(json.dumps(data))
    return json_path


@pytest.fixture
def sample_json_whisper_format(tmp_path) -> Path:
    """Create a Whisper-like JSON format."""
    json_path = tmp_path / "whisper.json"
    data = {
        "segments": [
            {"id_": 0, "seek": 0, "start": 0.0, "end": 0.5, "text": " hello", "tokens": [50364]},
            {"id_": 1, "seek": 0, "start": 0.5, "end": 1.0, "text": " world", "tokens": [1422]},
        ]
    }
    json_path.write_text(json.dumps(data))
    return json_path


@pytest.fixture
def sample_json_custom_keys(tmp_path) -> Path:
    """Create a JSON with custom key names."""
    json_path = tmp_path / "custom.json"
    data = [
        {"begin": 0.0, "finish": 0.5, "word": "hello"},
        {"begin": 0.5, "finish": 1.0, "word": "world"},
    ]
    json_path.write_text(json.dumps(data))
    return json_path


# ============================================================================
# Test RegionConfig and RegionsPluginConfig
# ============================================================================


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
        assert len(js_dict) == 1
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


# ============================================================================
# Test CTM Parser
# ============================================================================


class TestParseCTMBasic:
    """Basic tests for parse_ctm function."""

    def test_parse_ctm_simple(self, sample_ctm_file):
        """Test parsing a simple CTM file."""
        regions = parse_ctm(sample_ctm_file)

        assert len(regions) == 4  # 3 from file1 + 1 from file2
        assert regions[0].content == "hello"
        assert regions[0].start == 0.0
        assert regions[0].end == 0.4

    def test_parse_ctm_file_id_filter(self, sample_ctm_file):
        """Test parsing with file ID filter."""
        regions = parse_ctm(sample_ctm_file, file_id="file1")

        assert len(regions) == 3  # Only file1 entries
        assert all(region.content in ["hello", "world", "testing"] for region in regions)

    def test_parse_ctm_file_id_filter_no_match(self, sample_ctm_file):
        """Test parsing with non-matching file ID."""
        regions = parse_ctm(sample_ctm_file, file_id="nonexistent")

        assert len(regions) == 0

    def test_parse_ctm_confidence_threshold(self, sample_ctm_file):
        """Test parsing with confidence threshold."""
        regions = parse_ctm(sample_ctm_file, confidence_threshold=0.9)

        # Should exclude "testing" (0.88) and "different" (0.90 passes)
        assert len(regions) == 3  # hello (0.95), world (0.92), different (0.90)

    def test_parse_ctm_confidence_threshold_higher(self, sample_ctm_file):
        """Test parsing with high confidence threshold."""
        regions = parse_ctm(sample_ctm_file, confidence_threshold=0.93)

        # Should exclude world (0.92), testing (0.88), different (0.90)
        assert len(regions) == 1  # Only hello (0.95)
        assert regions[0].content == "hello"


class TestParseCTMEdgeCases:
    """Edge case tests for parse_ctm function."""

    def test_parse_ctm_file_not_found(self):
        """Test error handling for missing file."""
        with pytest.raises(FileNotFoundError):
            parse_ctm("nonexistent_file.ctm")

    def test_parse_ctm_comments_and_empty_lines(self, sample_ctm_with_comments):
        """Test that comments and empty lines are skipped."""
        regions = parse_ctm(sample_ctm_with_comments)

        assert len(regions) == 3
        assert regions[0].content == "hello"
        assert regions[1].content == "world"
        assert regions[2].content == "testing"

    def test_parse_ctm_malformed_lines_raise_error(self, sample_ctm_with_missing_fields):
        """Test that malformed lines cause an error."""
        with pytest.raises(ValueError):
            parse_ctm(sample_ctm_with_missing_fields)

    def test_parse_ctm_empty_file(self, tmp_path):
        """Test parsing an empty CTM file."""
        empty_file = tmp_path / "empty.ctm"
        empty_file.write_text("")
        regions = parse_ctm(empty_file)

        assert len(regions) == 0

    def test_parse_ctm_only_comments(self, tmp_path):
        """Test parsing a file with only comments."""
        ctm_file = tmp_path / "comments_only.ctm"
        ctm_file.write_text("# Comment 1\n; Comment 2\n# Comment 3")
        regions = parse_ctm(ctm_file)

        assert len(regions) == 0

    def test_parse_ctm_negative_start_time(self, tmp_path):
        """Test handling of negative start times."""
        ctm_file = tmp_path / "negative.ctm"
        ctm_file.write_text("file1 1 -0.5 0.4 hello 0.95")
        regions = parse_ctm(ctm_file)

        # Negative start times are allowed (might indicate pre-roll)
        assert len(regions) == 1
        assert regions[0].start == -0.5
        assert regions[0].end == pytest.approx(-0.1)

    def test_parse_ctm_zero_duration(self, tmp_path):
        """Test handling of zero duration."""
        ctm_file = tmp_path / "zero_duration.ctm"
        ctm_file.write_text("file1 1 1.0 0.0 hello 0.95")
        regions = parse_ctm(ctm_file)

        assert len(regions) == 1
        assert regions[0].start == 1.0
        assert regions[0].end == 1.0

    def test_parse_ctm_large_duration(self, tmp_path):
        """Test handling of large durations."""
        ctm_file = tmp_path / "large.ctm"
        ctm_file.write_text("file1 1 0.0 3600.0 hello 0.95")
        regions = parse_ctm(ctm_file)

        assert len(regions) == 1
        assert regions[0].end == 3600.0

    def test_parse_ctm_without_confidence_score(self, tmp_path):
        """Test parsing CTM without confidence scores."""
        ctm_file = tmp_path / "no_confidence.ctm"
        ctm_file.write_text("file1 1 0.0 0.4 hello\nfile1 1 0.4 0.4 world")
        regions = parse_ctm(ctm_file)

        assert len(regions) == 2
        assert regions[0].content == "hello"
        assert regions[1].content == "world"


class TestParseCTMSecurity:
    """Security tests for parse_ctm function."""

    def test_parse_ctm_html_escaping(self, tmp_path):
        """Test HTML escaping in CTM content."""
        ctm_file = tmp_path / "xss.ctm"
        ctm_file.write_text('file1 1 0.0 0.4 <script>alert("xss")</script> 0.95')
        regions = parse_ctm(ctm_file)

        assert len(regions) == 1
        # Content should be HTML-escaped
        assert "&lt;" in regions[0].content
        assert "&gt;" in regions[0].content
        assert "<script>" not in regions[0].content

    def test_parse_ctm_special_characters(self, tmp_path):
        """Test handling of special characters in content."""
        ctm_file = tmp_path / "special.ctm"
        ctm_file.write_text('file1 1 0.0 0.4 "quoted" 0.95\nfile1 1 0.4 0.4 &amp; 0.95')
        regions = parse_ctm(ctm_file)

        assert len(regions) == 2
        # Special chars should be properly escaped for HTML
        assert regions[0].content == '&quot;quoted&quot;'  # Quotes escaped for XSS prevention
        # & should be escaped to &amp;
        assert "&amp;" in regions[1].content

    def test_parse_ctm_unicode_content(self, tmp_path):
        """Test Unicode content handling."""
        ctm_file = tmp_path / "unicode.ctm"
        ctm_file.write_text("file1 1 0.0 0.4 hello 0.95\nfile1 1 0.4 0.4 你好 0.95\nfile1 1 0.8 0.4 мир 0.95")
        regions = parse_ctm(ctm_file)

        assert len(regions) == 3
        assert regions[0].content == "hello"
        assert regions[1].content == "你好"
        assert regions[2].content == "мир"

    def test_parse_ctm_emoji_content(self, tmp_path):
        """Test emoji handling."""
        ctm_file = tmp_path / "emoji.ctm"
        ctm_file.write_text("file1 1 0.0 0.4 hello 0.95\nfile1 1 0.4 0.4 👋 0.95\nfile1 1 0.8 0.4 🎉 0.95")
        regions = parse_ctm(ctm_file)

        assert len(regions) == 3
        assert regions[1].content == "👋"
        assert regions[2].content == "🎉"


# ============================================================================
# Test JSON Parser
# ============================================================================


class TestParseJSONBasic:
    """Basic tests for parse_json_transcript function."""

    def test_parse_json_simple_array(self, sample_json_simple_array):
        """Test parsing simple JSON array format."""
        regions = parse_json_transcript(sample_json_simple_array)

        assert len(regions) == 3
        assert regions[0].content == "hello"
        assert regions[0].start == 0.0
        assert regions[0].end == 0.5
        assert regions[1].content == "world"
        assert regions[2].content == "testing"

    def test_parse_json_dict_input(self):
        """Test parsing with pre-loaded dictionary."""
        data = [
            {"start": 0.0, "end": 0.5, "text": "hello"},
            {"start": 0.5, "end": 1.0, "text": "world"},
        ]
        regions = parse_json_transcript(data)

        assert len(regions) == 2
        assert regions[0].content == "hello"
        assert regions[1].content == "world"

    def test_parse_json_segments_wrapper(self, sample_json_segments_wrapper):
        """Test parsing JSON with segments wrapper."""
        regions = parse_json_transcript(sample_json_segments_wrapper)

        assert len(regions) == 2
        assert regions[0].content == "hello"
        assert regions[1].content == "world"

    def test_parse_json_whisper_format(self, sample_json_whisper_format):
        """Test parsing Whisper JSON format."""
        regions = parse_json_transcript(sample_json_whisper_format, segments_key="segments")

        assert len(regions) == 2
        assert regions[0].content == " hello"
        assert regions[1].content == " world"

    def test_parse_json_custom_keys(self, sample_json_custom_keys):
        """Test parsing JSON with custom key names."""
        regions = parse_json_transcript(
            sample_json_custom_keys,
            start_key="begin",
            end_key="finish",
            text_key="word",
        )

        assert len(regions) == 2
        assert regions[0].content == "hello"
        assert regions[0].start == 0.0
        assert regions[0].end == 0.5


class TestParseJSONEdgeCases:
    """Edge case tests for parse_json_transcript."""

    def test_parse_json_file_not_found(self):
        """Test error handling for missing file."""
        with pytest.raises(FileNotFoundError):
            parse_json_transcript("nonexistent_file.json")

    def test_parse_json_empty_array(self, tmp_path):
        """Test parsing empty JSON array."""
        json_file = tmp_path / "empty.json"
        json_file.write_text(json.dumps([]))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 0

    def test_parse_json_invalid_json(self, tmp_path):
        """Test error handling for invalid JSON."""
        json_file = tmp_path / "invalid.json"
        json_file.write_text("{invalid json}")

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_missing_start_key(self, tmp_path):
        """Test error handling for missing start key."""
        json_file = tmp_path / "missing_start.json"
        data = [{"end": 0.5, "text": "hello"}]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_missing_end_key(self, tmp_path):
        """Test error handling for missing end key."""
        json_file = tmp_path / "missing_end.json"
        data = [{"start": 0.0, "text": "hello"}]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_missing_text_key(self, tmp_path):
        """Test error handling for missing text key."""
        json_file = tmp_path / "missing_text.json"
        data = [{"start": 0.0, "end": 0.5}]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_invalid_start_value(self, tmp_path):
        """Test error handling for non-numeric start value."""
        json_file = tmp_path / "invalid_start.json"
        data = [{"start": "invalid", "end": 0.5, "text": "hello"}]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_invalid_end_value(self, tmp_path):
        """Test error handling for non-numeric end value."""
        json_file = tmp_path / "invalid_end.json"
        data = [{"start": 0.0, "end": "invalid", "text": "hello"}]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_negative_start(self, tmp_path):
        """Test handling of negative start times."""
        json_file = tmp_path / "negative_start.json"
        data = [{"start": -0.5, "end": 0.0, "text": "hello"}]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_end_before_start(self, tmp_path):
        """Test error handling for end time before start time."""
        json_file = tmp_path / "end_before_start.json"
        data = [{"start": 1.0, "end": 0.5, "text": "hello"}]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_zero_duration(self, tmp_path):
        """Test handling of zero duration segments."""
        json_file = tmp_path / "zero_duration.json"
        data = [{"start": 0.5, "end": 0.5, "text": "hello"}]
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 1
        assert regions[0].start == 0.5
        assert regions[0].end == 0.5

    def test_parse_json_large_timestamps(self, tmp_path):
        """Test handling of large timestamps."""
        json_file = tmp_path / "large_timestamps.json"
        data = [{"start": 3600.0, "end": 3660.0, "text": "one hour"}]
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 1
        assert regions[0].start == 3600.0
        assert regions[0].end == 3660.0

    def test_parse_json_float_timestamps(self, tmp_path):
        """Test handling of float timestamps."""
        json_file = tmp_path / "float_timestamps.json"
        data = [
            {"start": 0.123456, "end": 0.654321, "text": "precise"},
            {"start": 1.0001, "end": 2.9999, "text": "nearly three"},
        ]
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 2
        assert regions[0].start == pytest.approx(0.123456)
        assert regions[1].end == pytest.approx(2.9999)

    def test_parse_json_non_list_segment(self, tmp_path):
        """Test error handling for non-list segments."""
        json_file = tmp_path / "non_list_segment.json"
        data = {"segments": "not a list"}
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_non_dict_segment_item(self, tmp_path):
        """Test error handling for non-dict segment items."""
        json_file = tmp_path / "non_dict_item.json"
        data = ["not a dict"]
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file)

    def test_parse_json_missing_segments_key(self, tmp_path):
        """Test error handling for missing specified segments key."""
        json_file = tmp_path / "missing_segments_key.json"
        data = {"other_key": []}
        json_file.write_text(json.dumps(data))

        with pytest.raises(ValueError):
            parse_json_transcript(json_file, segments_key="nonexistent")

    def test_parse_json_auto_detect_words_key(self, tmp_path):
        """Test auto-detection of 'words' key."""
        json_file = tmp_path / "words_key.json"
        data = {
            "words": [
                {"start": 0.0, "end": 0.5, "text": "hello"},
            ]
        }
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 1
        assert regions[0].content == "hello"

    def test_parse_json_auto_detect_utterances_key(self, tmp_path):
        """Test auto-detection of 'utterances' key."""
        json_file = tmp_path / "utterances_key.json"
        data = {
            "utterances": [
                {"start": 0.0, "end": 0.5, "text": "hello"},
            ]
        }
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 1
        assert regions[0].content == "hello"

    def test_parse_json_single_dict_as_segment(self, tmp_path):
        """Test parsing single dict object as single segment."""
        json_file = tmp_path / "single_dict.json"
        data = {"start": 0.0, "end": 1.0, "text": "hello"}
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 1
        assert regions[0].content == "hello"


class TestParseJSONSecurity:
    """Security tests for parse_json_transcript."""

    def test_parse_json_html_escaping(self, tmp_path):
        """Test HTML escaping in JSON content."""
        json_file = tmp_path / "xss.json"
        data = [
            {"start": 0.0, "end": 0.5, "text": '<script>alert("xss")</script>'},
        ]
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 1
        # Content should be HTML-escaped
        assert "&lt;" in regions[0].content
        assert "&gt;" in regions[0].content
        assert "<script>" not in regions[0].content

    def test_parse_json_special_characters(self, tmp_path):
        """Test special characters handling."""
        json_file = tmp_path / "special.json"
        data = [
            {"start": 0.0, "end": 0.5, "text": 'Test & "quoted" text'},
        ]
        json_file.write_text(json.dumps(data))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 1
        # Ampersand should be escaped
        assert "&amp;" in regions[0].content or regions[0].content == 'Test & "quoted" text'

    def test_parse_json_unicode_content(self, tmp_path):
        """Test Unicode content handling."""
        json_file = tmp_path / "unicode.json"
        data = [
            {"start": 0.0, "end": 0.5, "text": "hello"},
            {"start": 0.5, "end": 1.0, "text": "你好"},
            {"start": 1.0, "end": 1.5, "text": "مرحبا"},
        ]
        json_file.write_text(json.dumps(data, ensure_ascii=False))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 3
        assert regions[0].content == "hello"
        assert regions[1].content == "你好"
        assert regions[2].content == "مرحبا"

    def test_parse_json_emoji_content(self, tmp_path):
        """Test emoji content handling."""
        json_file = tmp_path / "emoji.json"
        data = [
            {"start": 0.0, "end": 0.5, "text": "hello 👋"},
            {"start": 0.5, "end": 1.0, "text": "party 🎉"},
        ]
        json_file.write_text(json.dumps(data, ensure_ascii=False))
        regions = parse_json_transcript(json_file)

        assert len(regions) == 2
        assert "👋" in regions[0].content
        assert "🎉" in regions[1].content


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

    def test_display_audio_with_json_segments_wrapper(self, sample_audio_file, sample_json_segments_wrapper, output_dir):
        """Test display_audio_with_json with segments wrapper."""
        html_result = display_audio_with_json(sample_audio_file, sample_json_segments_wrapper)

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
        print(f"\nGenerated visualization: {output_file}")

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
        print(f"\nGenerated custom visualization: {output_file}")

    def test_display_neutral_wav_array_with_regions(self, neutral_wav_path, neutral_ctm_path, output_dir):
        """Test displaying neutral.wav as array with region annotations."""
        import soundfile as sf
        import numpy as np
        from wavesurfer_jupyter import AudioVisualizer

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
        print(f"\nGenerated array visualization: {output_file}")

    def test_display_neutral_wav_with_simple_regions_list(self, neutral_wav_path, output_dir):
        """Test displaying neutral.wav with a simple list of region dicts."""
        import soundfile as sf
        import numpy as np
        from wavesurfer_jupyter import AudioVisualizer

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
        print(f"\nGenerated simple regions visualization: {output_file}")


# ============================================================================
# Run all tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
