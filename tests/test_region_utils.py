"""Tests for region_utils module.

This test suite covers:
1. SimpleRegion dataclass
2. Region validation functions
3. normalize_regions function with all supported formats
4. regions_from_audio_array function
5. regions_from_preloaded_data function
6. Edge cases and error handling
"""

import pytest

from wavesurfer_jupyter import RegionConfig, SimpleRegion
from wavesurfer_jupyter.region_utils import (
    normalize_regions,
    regions_from_audio_array,
    regions_from_preloaded_data,
    validate_region_boundaries,
    validate_region_id,
)

# ============================================================================
# Test SimpleRegion Dataclass
# ============================================================================


class TestSimpleRegion:
    """Tests for SimpleRegion dataclass."""

    def test_simple_region_creation(self):
        """Test basic SimpleRegion creation."""
        region = SimpleRegion(start=0.5, end=1.2, id_="word_001")
        assert region.start == 0.5
        assert region.end == 1.2
        assert region.id_ == "word_001"

    def test_simple_region_with_numeric_id(self):
        """Test SimpleRegion with numeric ID."""
        region = SimpleRegion(start=0.0, end=1.0, id_="123")
        assert region.id_ == "123"


# ============================================================================
# Test Validation Functions
# ============================================================================


class TestValidationFunctions:
    """Tests for validation utility functions."""

    def test_validate_region_boundaries_valid(self):
        """Test validation with valid boundaries."""
        # Should not raise
        validate_region_boundaries(0.0, 1.0, "test")
        validate_region_boundaries(0.5, 0.5, "test")  # Zero duration is allowed
        validate_region_boundaries(0.0, 100.0, "test")

    def test_validate_region_boundaries_negative_start(self):
        """Test validation rejects negative start time."""
        with pytest.raises(ValueError, match="negative start time"):
            validate_region_boundaries(-0.5, 1.0, "test")

    def test_validate_region_boundaries_end_before_start(self):
        """Test validation rejects end before start."""
        with pytest.raises(ValueError, match="end time before start time"):
            validate_region_boundaries(1.0, 0.5, "test")

    def test_validate_region_id_valid(self):
        """Test ID validation with valid IDs."""
        assert validate_region_id("test") == "test"
        assert validate_region_id(123) == "123"
        assert validate_region_id("word_001") == "word_001"

    def test_validate_region_id_none(self):
        """Test ID validation rejects None."""
        with pytest.raises(ValueError, match="cannot be None"):
            validate_region_id(None)

    def test_validate_region_id_empty_string(self):
        """Test ID validation rejects empty string."""
        with pytest.raises(ValueError, match="cannot be empty string"):
            validate_region_id("")


# ============================================================================
# Test normalize_regions with Different Formats
# ============================================================================


class TestNormalizeRegionsTuples:
    """Tests for normalize_regions with tuple format."""

    def test_normalize_tuples_basic(self):
        """Test normalizing basic tuple format."""
        regions = [
            (0.0, 0.5, "word1"),
            (0.5, 1.0, "word2"),
            (1.0, 1.5, "word3"),
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 3
        assert all(isinstance(r, RegionConfig) for r in normalized)
        assert normalized[0].start == 0.0
        assert normalized[0].end == 0.5
        assert normalized[0].id_ == "word1"
        assert normalized[1].id_ == "word2"
        assert normalized[2].id_ == "word3"

    def test_normalize_tuples_with_numeric_ids(self):
        """Test normalizing tuples with numeric IDs."""
        regions = [
            (0.0, 0.5, 1),
            (0.5, 1.0, 2),
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        assert normalized[0].id_ == "1"
        assert normalized[1].id_ == "2"

    def test_normalize_tuples_wrong_length(self):
        """Test error on tuples with wrong number of elements."""
        regions = [(0.0, 0.5)]  # Missing id_
        with pytest.raises(ValueError, match="must have exactly 3 elements"):
            normalize_regions(regions)

    def test_normalize_tuples_invalid_start(self):
        """Test error on invalid start time."""
        regions = [(-0.5, 1.0, "test")]
        with pytest.raises(ValueError, match="negative start time"):
            normalize_regions(regions)

    def test_normalize_tuples_invalid_end(self):
        """Test error on invalid end time."""
        regions = [(1.0, 0.5, "test")]
        with pytest.raises(ValueError, match="end time before start time"):
            normalize_regions(regions)

    def test_normalize_tuples_none_id(self):
        """Test error on None ID."""
        regions = [(0.0, 1.0, None)]
        with pytest.raises(ValueError, match="cannot be None"):
            normalize_regions(regions)


class TestNormalizeRegionsSimpleRegion:
    """Tests for normalize_regions with SimpleRegion instances."""

    def test_normalize_simple_regions(self):
        """Test normalizing SimpleRegion instances."""
        regions = [
            SimpleRegion(start=0.0, end=0.5, id_="seg1"),
            SimpleRegion(start=0.5, end=1.0, id_="seg2"),
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        assert all(isinstance(r, RegionConfig) for r in normalized)
        assert normalized[0].start == 0.0
        assert normalized[0].end == 0.5
        assert normalized[0].id_ == "seg1"

    def test_normalize_simple_regions_invalid(self):
        """Test error on invalid SimpleRegion."""
        regions = [SimpleRegion(start=1.0, end=0.5, id_="test")]
        with pytest.raises(ValueError, match="end time before start time"):
            normalize_regions(regions)


class TestNormalizeRegionsRegionConfig:
    """Tests for normalize_regions with RegionConfig instances."""

    def test_normalize_region_configs(self):
        """Test normalizing RegionConfig instances (pass-through)."""
        regions = [
            RegionConfig(start=0.0, end=0.5, id_="word1", content="hello"),
            RegionConfig(start=0.5, end=1.0, id_="word2", content="world"),
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        assert normalized[0] is regions[0]  # Should be same object
        assert normalized[1] is regions[1]
        assert normalized[0].content == "hello"

    def test_normalize_region_configs_without_id(self):
        """Test normalizing RegionConfig without id_ (should pass through)."""
        regions = [
            RegionConfig(start=0.0, end=0.5, content="hello"),
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 1
        assert normalized[0].id_ is None


class TestNormalizeRegionsDicts:
    """Tests for normalize_regions with dictionary format."""

    def test_normalize_dicts_basic(self):
        """Test normalizing basic dictionary format."""
        regions = [
            {"start": 0.0, "end": 0.5, "id_": "word1"},
            {"start": 0.5, "end": 1.0, "id_": "word2"},
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        assert all(isinstance(r, RegionConfig) for r in normalized)
        assert normalized[0].id_ == "word1"
        assert normalized[1].id_ == "word2"

    def test_normalize_dicts_with_content(self):
        """Test normalizing dicts with content field."""
        regions = [
            {"start": 0.0, "end": 0.5, "id_": "word1", "content": "hello"},
            {"start": 0.5, "end": 1.0, "id_": "word2", "content": "world"},
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        assert normalized[0].content == "hello"
        assert normalized[1].content == "world"

    def test_normalize_dicts_missing_start(self):
        """Test error on dict missing start key."""
        regions = [{"end": 0.5, "id_": "test"}]
        with pytest.raises(ValueError, match="must have 'start' key"):
            normalize_regions(regions)

    def test_normalize_dicts_missing_end(self):
        """Test error on dict missing end key."""
        regions = [{"start": 0.0, "id_": "test"}]
        with pytest.raises(ValueError, match="must have either 'end' or 'duration' key"):
            normalize_regions(regions)

    def test_normalize_dicts_without_id(self):
        """Test normalizing dicts without id_ (backward compatibility)."""
        regions = [{"start": 0.0, "end": 0.5, "content": "hello"}]
        normalized = normalize_regions(regions)
        
        assert len(normalized) == 1
        assert normalized[0].id_ is None
        assert normalized[0].content == "hello"

    def test_normalize_dicts_with_duration(self):
        """Test normalizing dicts with duration (CTM-style)."""
        regions = [
            {"start": 0.0, "duration": 0.5, "id_": "word1", "content": "hello"},
            {"start": 0.5, "duration": 0.5, "id_": "word2", "content": "world"},
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        assert normalized[0].start == 0.0
        assert normalized[0].end == 0.5
        assert normalized[0].id_ == "word1"
        assert normalized[0].content == "hello"
        assert normalized[1].start == 0.5
        assert normalized[1].end == 1.0

    def test_normalize_dicts_duration_without_id(self):
        """Test normalizing dicts with duration but without id_."""
        regions = [{"start": 0.0, "duration": 0.5, "content": "hello"}]
        normalized = normalize_regions(regions)

        assert len(normalized) == 1
        assert normalized[0].start == 0.0
        assert normalized[0].end == 0.5
        assert normalized[0].id_ is None
        assert normalized[0].content == "hello"

    def test_normalize_dicts_zero_duration(self):
        """Test normalizing dicts with zero duration."""
        regions = [{"start": 0.5, "duration": 0.0, "id_": "point"}]
        normalized = normalize_regions(regions)

        assert len(normalized) == 1
        assert normalized[0].start == 0.5
        assert normalized[0].end == 0.5

    def test_normalize_dicts_negative_duration(self):
        """Test error on negative duration."""
        regions = [{"start": 0.5, "duration": -0.5, "id_": "test"}]
        with pytest.raises(ValueError, match="end time before start time"):
            normalize_regions(regions)

    def test_normalize_dicts_missing_both_end_and_duration(self):
        """Test error when dict has neither end nor duration."""
        regions = [{"start": 0.0, "id_": "test"}]
        with pytest.raises(ValueError, match="must have either 'end' or 'duration' key"):
            normalize_regions(regions)

    def test_normalize_dicts_mixed_end_and_duration(self):
        """Test that end takes precedence when both end and duration are present."""
        regions = [
            {"start": 0.0, "end": 0.5, "duration": 1.0, "id_": "word1"},  # end should be used
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 1
        assert normalized[0].end == 0.5  # Should use 'end', not start + duration


class TestNormalizeRegionsMixed:
    """Tests for normalize_regions with mixed formats."""

    def test_normalize_mixed_formats(self):
        """Test normalizing mixed region formats."""
        regions = [
            (0.0, 0.5, "word1"),  # Tuple
            SimpleRegion(start=0.5, end=1.0, id_="word2"),  # SimpleRegion
            RegionConfig(start=1.0, end=1.5, id_="word3", content="test"),  # RegionConfig
            {"start": 1.5, "end": 2.0, "id_": "word4"},  # Dict
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 4
        assert all(isinstance(r, RegionConfig) for r in normalized)
        assert normalized[0].id_ == "word1"
        assert normalized[1].id_ == "word2"
        assert normalized[2].id_ == "word3"
        assert normalized[2].content == "test"
        assert normalized[3].id_ == "word4"


class TestNormalizeRegionsEdgeCases:
    """Edge case tests for normalize_regions."""

    def test_normalize_empty_list(self):
        """Test normalizing empty list."""
        normalized = normalize_regions([])
        assert normalized == []

    def test_normalize_not_a_list(self):
        """Test error on non-list input."""
        with pytest.raises(TypeError, match="must be a list"):
            normalize_regions("not a list")

    def test_normalize_unsupported_type(self):
        """Test error on unsupported region type."""
        regions = ["invalid"]
        with pytest.raises(ValueError, match="unsupported type"):
            normalize_regions(regions)

    def test_normalize_without_validation(self):
        """Test normalizing without validation."""
        # This should not raise even though start > end
        regions = [(1.0, 0.5, "test")]
        normalized = normalize_regions(regions, validate=False)
        assert len(normalized) == 1
        assert normalized[0].start == 1.0
        assert normalized[0].end == 0.5

    def test_normalize_zero_duration(self):
        """Test normalizing zero-duration regions."""
        regions = [(0.5, 0.5, "point")]
        normalized = normalize_regions(regions)
        assert len(normalized) == 1
        assert normalized[0].start == 0.5
        assert normalized[0].end == 0.5

    def test_normalize_large_timestamps(self):
        """Test normalizing regions with large timestamps."""
        regions = [(3600.0, 7200.0, "hour")]
        normalized = normalize_regions(regions)
        assert len(normalized) == 1
        assert normalized[0].start == 3600.0
        assert normalized[0].end == 7200.0


# ============================================================================
# Test regions_from_audio_array
# ============================================================================


class TestRegionsFromAudioArray:
    """Tests for regions_from_audio_array function."""

    def test_regions_from_audio_array_tuples(self):
        """Test regions_from_audio_array with tuples."""
        regions = [(0.0, 0.5, "seg1"), (0.5, 1.0, "seg2")]
        result = regions_from_audio_array(regions)

        assert len(result) == 2
        assert all(isinstance(r, RegionConfig) for r in result)
        assert result[0].id_ == "seg1"

    def test_regions_from_audio_array_validation(self):
        """Test that validation is applied by default."""
        regions = [(-0.5, 1.0, "test")]
        with pytest.raises(ValueError, match="negative start time"):
            regions_from_audio_array(regions)

    def test_regions_from_audio_array_no_validation(self):
        """Test disabling validation."""
        regions = [(1.0, 0.5, "test")]
        result = regions_from_audio_array(regions, validate=False)
        assert len(result) == 1


# ============================================================================
# Test regions_from_preloaded_data
# ============================================================================


class TestRegionsFromPreloadedData:
    """Tests for regions_from_preloaded_data function."""

    def test_regions_from_preloaded_list(self):
        """Test with preloaded list of dicts."""
        data = [
            {"start": 0.0, "end": 0.4, "id_": "word_0", "content": "hello"},
            {"start": 0.4, "end": 0.8, "id_": "word_1", "content": "world"},
        ]
        regions = regions_from_preloaded_data(data)

        assert len(regions) == 2
        assert regions[0].id_ == "word_0"
        assert regions[0].content == "hello"
        assert regions[1].id_ == "word_1"
        assert regions[1].content == "world"

    def test_regions_from_preloaded_dict_segments(self):
        """Test with dict containing 'segments' key."""
        data = {
            "segments": [
                {"start": 0.0, "end": 0.5, "id_": "seg_0", "content": "hello"},
                {"start": 0.5, "end": 1.0, "id_": "seg_1", "content": "world"},
            ]
        }
        regions = regions_from_preloaded_data(data)

        assert len(regions) == 2
        assert regions[0].id_ == "seg_0"
        assert regions[1].id_ == "seg_1"

    def test_regions_from_preloaded_dict_words(self):
        """Test with dict containing 'words' key."""
        data = {
            "words": [
                {"start": 0.0, "end": 0.5, "id_": "w0"},
            ]
        }
        regions = regions_from_preloaded_data(data)

        assert len(regions) == 1
        assert regions[0].id_ == "w0"

    def test_regions_from_preloaded_dict_utterances(self):
        """Test with dict containing 'utterances' key."""
        data = {
            "utterances": [
                {"start": 0.0, "end": 1.0, "id_": "utt1"},
            ]
        }
        regions = regions_from_preloaded_data(data)

        assert len(regions) == 1

    def test_regions_from_preloaded_dict_regions(self):
        """Test with dict containing 'regions' key."""
        data = {
            "regions": [
                {"start": 0.0, "end": 1.0, "id_": "r1"},
            ]
        }
        regions = regions_from_preloaded_data(data)

        assert len(regions) == 1

    def test_regions_from_preloaded_dict_no_segments_key(self):
        """Test error when dict has no recognized segments key."""
        data = {"other_key": []}
        with pytest.raises(ValueError, match="must contain one of these keys"):
            regions_from_preloaded_data(data)

    def test_regions_from_preloaded_not_list_or_dict(self):
        """Test error on invalid data type."""
        with pytest.raises(ValueError, match="must be a list or dict"):
            regions_from_preloaded_data("invalid")

    def test_regions_from_preloaded_validation(self):
        """Test that validation is applied."""
        data = [{"start": -0.5, "end": 1.0, "id_": "test"}]
        with pytest.raises(ValueError, match="negative start time"):
            regions_from_preloaded_data(data)

    def test_regions_from_preloaded_no_validation(self):
        """Test disabling validation."""
        data = [{"start": 1.0, "end": 0.5, "id_": "test"}]
        regions = regions_from_preloaded_data(data, validate=False)
        assert len(regions) == 1


# ============================================================================
# Test Integration with AudioVisualizer
# ============================================================================


class TestRegionUtilsIntegration:
    """Integration tests with AudioVisualizer."""

    def test_display_from_array_with_tuple_regions(self):
        """Test display_from_array accepts tuple regions."""
        pytest.importorskip("numpy")
        pytest.importorskip("soundfile")
        
        import numpy as np

        from wavesurfer_jupyter import AudioVisualizer

        audio = np.random.randn(16000)
        regions = [(0.0, 0.5, "word1"), (0.5, 1.0, "word2")]

        viz = AudioVisualizer()
        result = viz.display_from_array(audio, sample_rate=16000, regions=regions)

        assert result is not None
        assert "word1" in result.data or "WaveSurfer" in result.data

    def test_display_from_array_with_simple_region(self):
        """Test display_from_array accepts SimpleRegion instances."""
        pytest.importorskip("numpy")
        pytest.importorskip("soundfile")
        
        import numpy as np

        from wavesurfer_jupyter import AudioVisualizer

        audio = np.random.randn(16000)
        regions = [
            SimpleRegion(start=0.0, end=0.5, id_="seg1"),
            SimpleRegion(start=0.5, end=1.0, id_="seg2"),
        ]

        viz = AudioVisualizer()
        result = viz.display_from_array(audio, sample_rate=16000, regions=regions)

        assert result is not None

    def test_display_from_array_with_mixed_regions(self):
        """Test display_from_array accepts mixed region formats."""
        pytest.importorskip("numpy")
        pytest.importorskip("soundfile")
        
        import numpy as np

        from wavesurfer_jupyter import AudioVisualizer

        audio = np.random.randn(16000)
        regions = [
            (0.0, 0.3, "word1"),
            SimpleRegion(start=0.3, end=0.6, id_="word2"),
            {"start": 0.6, "end": 1.0, "id_": "word3", "content": "test"},
        ]

        viz = AudioVisualizer()
        result = viz.display_from_array(audio, sample_rate=16000, regions=regions)

        assert result is not None


# ============================================================================
# Test Overlapping and Edge Case Regions
# ============================================================================


class TestOverlappingRegions:
    """Tests for overlapping and edge case region scenarios."""

    def test_normalize_overlapping_regions(self):
        """Test normalizing overlapping regions (should be allowed)."""
        regions = [
            (0.0, 1.0, "region1"),
            (0.5, 1.5, "region2"),  # Overlaps with region1
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        # Overlapping is allowed - no error should be raised

    def test_normalize_adjacent_regions(self):
        """Test normalizing adjacent regions."""
        regions = [
            (0.0, 0.5, "region1"),
            (0.5, 1.0, "region2"),  # Starts where region1 ends
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2

    def test_normalize_contained_regions(self):
        """Test normalizing regions where one contains another."""
        regions = [
            (0.0, 2.0, "outer"),
            (0.5, 1.0, "inner"),  # Contained within outer
        ]
        normalized = normalize_regions(regions)

        assert len(normalized) == 2

    def test_normalize_duplicate_ids(self):
        """Test normalizing regions with duplicate IDs (should be allowed)."""
        regions = [
            (0.0, 0.5, "same_id"),
            (0.5, 1.0, "same_id"),
        ]
        # Duplicate IDs are allowed - it's up to the user to manage uniqueness
        normalized = normalize_regions(regions)

        assert len(normalized) == 2
        assert normalized[0].id_ == "same_id"
        assert normalized[1].id_ == "same_id"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
