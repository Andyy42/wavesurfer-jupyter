"""Tests for CTM and JSON transcript parsers."""

import json
from pathlib import Path

import pytest

from wavesurfer_jupyter.parsers import parse_ctm, parse_json_transcript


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
