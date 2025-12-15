"""Utilities for region handling and conversion.

This module provides utilities for converting various region formats into
a unified internal representation (RegionConfig objects).

The module supports:
- Tuple format: (start, end, id_)
- Dataclass format: objects with start, end, id_ attributes
- Dictionary format: {'start': ..., 'end': ..., 'id_': ...}
- RegionConfig objects (pass-through)

This follows common speech/audio annotation conventions where regions represent
time-aligned segments with identifiers (e.g., word IDs, segment IDs).
"""

from dataclasses import dataclass
from typing import Any, Union

from wavesurfer_jupyter.config import RegionConfig


@dataclass
class SimpleRegion:
    """Simple region representation with minimal fields.
    
    This is a lightweight dataclass for representing regions with just
    the essential timing and identifier information. It can be used as
    an alternative to the full RegionConfig when you don't need styling
    or other advanced features.
    
    Args:
        start (float): Start time in seconds.
        end (float): End time in seconds.
        id_ (str): Unique identifier for the region.
    
    Example::
        
        region = SimpleRegion(start=0.5, end=1.2, id_="word_001")
    """
    start: float
    end: float
    id_: str


def validate_region_boundaries(start: float, end: float, id_: str) -> None:
    """Validate region timing boundaries.
    
    Args:
        start (float): Start time in seconds.
        end (float): End time in seconds.
        id_ (str): Region identifier (for error messages).
    
    Raises:
        ValueError: If boundaries are invalid.
    
    Note:
        - Start time must be >= 0
        - End time must be >= start time
        - Zero-duration regions (start == end) are allowed
    """
    if start < 0:
        raise ValueError(f"Region '{id_}' has negative start time: {start}")
    
    if end < start:
        raise ValueError(
            f"Region '{id_}' has end time before start time: "
            f"start={start}, end={end}"
        )


def validate_region_id(id_: Any) -> str:
    """Validate and convert region identifier to string.
    
    Args:
        id_: Region identifier (will be converted to string).
    
    Returns:
        str: String representation of the identifier.
    
    Raises:
        ValueError: If id_ is None or empty string.
    """
    if id_ is None:
        raise ValueError("Region id_ cannot be None")
    
    id_str = str(id_)
    if not id_str:
        raise ValueError("Region id_ cannot be empty string")
    
    return id_str


def normalize_regions(
    regions: Union[
        list[tuple[float, float, str]],
        list[SimpleRegion],
        list[RegionConfig],
        list[dict],
    ],
    validate: bool = True,
) -> list[RegionConfig]:
    """Convert various region formats to unified RegionConfig representation.
    
    This function accepts regions in multiple formats and converts them to
    a standardized list of RegionConfig objects. This provides a unified
    internal representation regardless of the input format.
    
    Supported input formats:
    1. List of tuples: [(start, end, id_), ...] or [(start, duration, id_), ...]
    2. List of SimpleRegion dataclass instances
    3. List of RegionConfig instances (pass-through)
    4. List of dictionaries with 'start' and either 'end' or 'duration' keys (id_ is optional)
    
    Args:
        regions: List of regions in any supported format.
        validate (bool): Whether to validate region boundaries and IDs.
            Default: True.
    
    Returns:
        List[RegionConfig]: Normalized list of RegionConfig objects.
    
    Raises:
        TypeError: If regions format is not recognized.
        ValueError: If validation fails (when validate=True).
    
    Example::
        
        # From tuples with end time
        regions = [(0.0, 0.5, "word1"), (0.5, 1.0, "word2")]
        normalized = normalize_regions(regions)
        
        # From SimpleRegion instances
        regions = [
            SimpleRegion(start=0.0, end=0.5, id_="word1"),
            SimpleRegion(start=0.5, end=1.0, id_="word2"),
        ]
        normalized = normalize_regions(regions)
        
        # From dictionaries with end time
        regions = [
            {"start": 0.0, "end": 0.5, "id_": "word1"},
            {"start": 0.5, "end": 1.0, "id_": "word2"},
        ]
        normalized = normalize_regions(regions)
        
        # From dictionaries with duration (CTM-style)
        regions = [
            {"start": 0.0, "duration": 0.5, "id_": "word1", "content": "hello"},
            {"start": 0.5, "duration": 0.5, "id_": "word2", "content": "world"},
        ]
        normalized = normalize_regions(regions)
        
        # From dictionaries (without id_, for backward compatibility)
        regions = [
            {"start": 0.0, "end": 0.5, "content": "hello"},
            {"start": 0.5, "end": 1.0, "content": "world"},
        ]
        normalized = normalize_regions(regions)
    
    Note:
        This function follows common speech/audio annotation conventions where
        regions represent time-aligned segments. The CTM format uses (start, duration)
        which is automatically converted to (start, end) internally.
    """
    if not isinstance(regions, list):
        raise TypeError(f"regions must be a list, got {type(regions).__name__}")
    
    if len(regions) == 0:
        return []
    
    normalized = []
    
    for idx, region in enumerate(regions):
        try:
            # Case 1: Already a RegionConfig - pass through
            if isinstance(region, RegionConfig):
                if validate and region.id_ is not None:
                    validate_region_boundaries(region.start, region.end, region.id_)
                normalized.append(region)
            
            # Case 2: Tuple format (start, end, id_)
            elif isinstance(region, tuple):
                if len(region) != 3:
                    raise ValueError(
                        f"Tuple region at index {idx} must have exactly 3 elements "
                        f"(start, end, id_), got {len(region)}"
                    )
                
                start, end, id_ = region
                start = float(start)
                end = float(end)
                id_str = validate_region_id(id_) if validate else str(id_)
                
                if validate:
                    validate_region_boundaries(start, end, id_str)
                
                normalized.append(RegionConfig(start=start, end=end, id_=id_str))
            
            # Case 3: SimpleRegion or any object with start, end, id_ attributes
            elif hasattr(region, 'start') and hasattr(region, 'end') and hasattr(region, 'id_'):
                start = float(region.start)  # type: ignore[attr-defined]
                end = float(region.end)  # type: ignore[attr-defined]
                id_str = validate_region_id(region.id_) if validate else str(region.id_)  # type: ignore[attr-defined]
                
                if validate:
                    validate_region_boundaries(start, end, id_str)
                
                normalized.append(RegionConfig(start=start, end=end, id_=id_str))
            
            # Case 4: Dictionary format
            elif isinstance(region, dict):
                # Support both start/end and start/duration formats (CTM-style)
                has_end = 'end' in region
                has_duration = 'duration' in region
                
                if 'start' not in region:
                    raise ValueError(
                        f"Dictionary region at index {idx} must have 'start' key. "
                        f"Got keys: {list(region.keys())}"
                    )
                
                if not has_end and not has_duration:
                    raise ValueError(
                        f"Dictionary region at index {idx} must have either 'end' or 'duration' key. "
                        f"Got keys: {list(region.keys())}"
                    )
                
                start = float(region['start'])
                
                # Calculate end time from either end or duration
                if has_end:
                    end = float(region['end'])
                else:  # has_duration
                    duration = float(region['duration'])
                    end = start + duration
                
                # id_ is optional for backward compatibility
                # If not provided, auto-generate one
                if 'id_' in region:
                    id_str = validate_region_id(region['id_']) if validate else str(region['id_'])
                else:
                    # Auto-generate ID if not provided
                    id_str = None
                
                if validate and id_str is not None:
                    validate_region_boundaries(start, end, id_str)
                elif validate:
                    # Validate even without ID
                    validate_region_boundaries(start, end, f"region_{idx}")
                
                # Include optional content if provided
                content = region.get('content')
                normalized.append(
                    RegionConfig(start=start, end=end, id_=id_str, content=content)
                )
            
            else:
                raise TypeError(
                    f"Region at index {idx} has unsupported type: {type(region).__name__}. "
                    f"Supported types: tuple, SimpleRegion, RegionConfig, dict"
                )
        
        except (ValueError, TypeError) as e:
            raise ValueError(f"Error processing region at index {idx}: {e}")
    
    return normalized


def regions_from_audio_array(
    regions: Union[
        list[tuple[float, float, str]],
        list[SimpleRegion],
        list[RegionConfig],
        list[dict],
    ],
    validate: bool = True,
) -> list[RegionConfig]:
    """Convert regions for audio array visualization.
    
    This is a convenience wrapper around normalize_regions() specifically
    for use with audio arrays. It provides the same functionality but with
    a more descriptive name for the audio array use case.
    
    Args:
        regions: List of regions in any supported format.
        validate (bool): Whether to validate region boundaries and IDs.
            Default: True.
    
    Returns:
        List[RegionConfig]: Normalized list of RegionConfig objects.
    
    Example::
        
        import numpy as np
        from wavesurfer_jupyter import AudioVisualizer
        from wavesurfer_jupyter.region_utils import regions_from_audio_array
        
        # Define regions as tuples
        regions = [(0.0, 0.5, "seg1"), (0.5, 1.0, "seg2")]
        
        # Convert to RegionConfig
        region_configs = regions_from_audio_array(regions)
        
        # Use with audio array
        audio = np.random.randn(16000)
        viz = AudioVisualizer()
        viz.display_from_array(audio, sample_rate=16000, regions=region_configs)
    """
    return normalize_regions(regions, validate=validate)


def regions_from_preloaded_data(
    data: Union[list[dict], dict],
    validate: bool = True,
) -> list[RegionConfig]:
    """Convert preloaded CTM or JSON data to regions.
    
    This function handles preloaded transcript data (already parsed from files)
    and converts it to RegionConfig objects. It supports both CTM-like and
    JSON-like data structures.
    
    Args:
        data: Preloaded data as list of dicts or dict with segments.
            Each segment/entry must have 'start', 'end', and 'id_' keys.
            For CTM-like data, you can also include 'content' for the word/text.
        validate (bool): Whether to validate region boundaries and IDs.
            Default: True.
    
    Returns:
        List[RegionConfig]: List of RegionConfig objects.
    
    Raises:
        ValueError: If data format is invalid or validation fails.
    
    Example::
        
        # CTM-like data (already parsed)
        ctm_data = [
            {"start": 0.0, "end": 0.4, "id_": "word_0", "content": "hello"},
            {"start": 0.4, "end": 0.8, "id_": "word_1", "content": "world"},
        ]
        regions = regions_from_preloaded_data(ctm_data)
        
        # JSON-like data with segments wrapper
        json_data = {
            "segments": [
                {"start": 0.0, "end": 0.5, "id_": "seg_0", "content": "hello"},
                {"start": 0.5, "end": 1.0, "id_": "seg_1", "content": "world"},
            ]
        }
        regions = regions_from_preloaded_data(json_data)
    """
    # Handle dict with segments key
    if isinstance(data, dict):
        # Try common segment keys
        segments_keys = ['segments', 'words', 'utterances', 'regions', 'items']
        segments = None
        
        for key in segments_keys:
            if key in data:
                segments = data[key]
                break
        
        if segments is None:
            raise ValueError(
                f"Dictionary data must contain one of these keys: {segments_keys}. "
                f"Got keys: {list(data.keys())}"
            )
        
        data = segments
    
    # Validate it's a list
    if not isinstance(data, list):
        raise ValueError(f"Data must be a list or dict with segments, got {type(data).__name__}")
    
    # Convert using normalize_regions
    return normalize_regions(data, validate=validate)
