"""Parsers for converting various transcript formats to regions.

This module provides functions to parse common transcript formats (CTM, JSON)
and convert them into RegionConfig objects suitable for visualization.
"""

import html
import json
from pathlib import Path
from typing import Optional, Union

from wavesurfer_jupyter.config import RegionConfig


def parse_ctm(
    ctm_path: Union[str, Path],
    file_id: Optional[str] = None,
    confidence_threshold: float = 0.0,
) -> list[RegionConfig]:
    """Parse a CTM (Conversation Time Mark) file into regions.

    CTM format is commonly used in speech recognition (e.g., Kaldi) with the format:
    file-id channel start-time duration word [confidence]

    Args:
        ctm_path (str or Path): Path to the CTM file.
        file_id (str, optional): Filter by specific file ID. If None, parse all entries.
            Default: None.
        confidence_threshold (float): Minimum confidence score to include a word.
            Only applies if confidence scores are present in the CTM file. Default: 0.0.

    Returns:
        List[RegionConfig]: List of regions representing each word with timing information.

    Raises:
        FileNotFoundError: If the CTM file does not exist.
        ValueError: If the CTM file has invalid format.

    Example:
        >>> regions = parse_ctm('transcript.ctm')
        >>> regions = parse_ctm('transcript.ctm', file_id='recording_001', confidence_threshold=0.5)

    Note:
        - Lines starting with '#' or ';' are treated as comments and skipped
        - Empty lines are skipped
        - The word text is HTML-escaped to prevent XSS attacks
        - Confidence scores are optional in CTM format
    """
    ctm_path = Path(ctm_path)

    if not ctm_path.exists():
        raise FileNotFoundError(f"CTM file not found: {ctm_path}")

    regions = []

    try:
        with open(ctm_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, start=1):
                # Skip comments and empty lines
                line = line.strip()
                if not line or line.startswith('#') or line.startswith(';'):
                    continue

                # Parse CTM line
                parts = line.split()
                if len(parts) < 5:
                    raise ValueError(
                        f"Invalid CTM format at line {line_num}: "
                        f"Expected at least 5 fields, got {len(parts)}"
                    )

                entry_file_id = parts[0]
                # channel = parts[1]  # Not currently used
                start_time = float(parts[2])
                duration = float(parts[3])
                word = parts[4]

                # Optional confidence score
                confidence = None
                if len(parts) >= 6:
                    try:
                        confidence = float(parts[5])
                    except ValueError:
                        # Confidence field exists but is not a number
                        pass

                # Filter by file_id if specified
                if file_id is not None and entry_file_id != file_id:
                    continue

                # Filter by confidence threshold
                if confidence is not None and confidence < confidence_threshold:
                    continue

                # Calculate end time
                end_time = start_time + duration

                # HTML-escape the word to prevent XSS
                sanitized_word = html.escape(word)

                # Create region
                region = RegionConfig(
                    start=start_time,
                    end=end_time,
                    content=sanitized_word,
                )
                regions.append(region)

    except (ValueError, IOError) as e:
        raise ValueError(f"Error parsing CTM file: {e}")

    return regions


def parse_json_transcript(
    json_path: Union[str, Path, dict],
    start_key: str = "start",
    end_key: str = "end",
    text_key: str = "text",
    segments_key: Optional[str] = None,
) -> list[RegionConfig]:
    """Parse a JSON transcript file into regions.

    Supports multiple JSON formats including:
    - Simple array: [{"start": 0.5, "end": 1.2, "text": "word"}, ...]
    - Segments wrapper: {"segments": [{"start": ..., "end": ..., "text": ...}]}
    - Whisper format with words/segments
    - Custom key names via parameters

    Args:
        json_path (str, Path, or dict): Path to JSON file or a pre-loaded dict.
        start_key (str): JSON key for start time. Default: "start".
        end_key (str): JSON key for end time. Default: "end".
        text_key (str): JSON key for text content. Default: "text".
        segments_key (str, optional): JSON key containing the segments array.
            If None, assumes the root is an array or tries common keys like
            "segments", "words", "utterances". Default: None.

    Returns:
        List[RegionConfig]: List of regions with timing and text information.

    Raises:
        FileNotFoundError: If the JSON file does not exist (when path is provided).
        ValueError: If the JSON structure is invalid or required keys are missing.

    Example:
        >>> # Simple array format
        >>> regions = parse_json_transcript('transcript.json')

        >>> # Whisper format with segments wrapper
        >>> regions = parse_json_transcript('whisper_output.json', segments_key='segments')

        >>> # Custom key names
        >>> regions = parse_json_transcript(
        ...     'custom.json',
        ...     start_key='begin_time',
        ...     end_key='finish_time',
        ...     text_key='word'
        ... )

        >>> # Pre-loaded dictionary
        >>> data = {"segments": [{"start": 0, "end": 1, "text": "hello"}]}
        >>> regions = parse_json_transcript(data, segments_key='segments')

    Note:
        - Text content is HTML-escaped to prevent XSS attacks
        - Handles nested structures automatically
        - Supports both file paths and pre-loaded dictionaries
    """
    # Load JSON data
    if isinstance(json_path, (dict, list)):
        # Pre-loaded data (dict or list)
        data = json_path
    else:
        # File path
        json_path = Path(json_path)
        if not json_path.exists():
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON file: {e}")

    # Find the segments array
    segments = None

    if isinstance(data, list):
        # Root is already an array
        segments = data
    elif isinstance(data, dict):
        if segments_key is not None:
            # Use specified key
            if segments_key not in data:
                raise ValueError(f"Key '{segments_key}' not found in JSON")
            segments = data[segments_key]
        else:
            # Try common keys
            common_keys = ['segments', 'words', 'utterances', 'results', 'items']
            for key in common_keys:
                if key in data:
                    segments = data[key]
                    break

            # If still not found, check if data itself looks like a single segment
            if segments is None:
                if all(k in data for k in [start_key, end_key, text_key]):
                    segments = [data]
                else:
                    raise ValueError(
                        f"Could not find segments array. Tried keys: {common_keys}. "
                        f"Please specify segments_key parameter."
                    )
    else:
        raise ValueError("JSON root must be a list or dict")

    # Validate segments is a list
    if not isinstance(segments, list):
        raise ValueError(f"Segments must be a list, got {type(segments).__name__}")

    # Parse segments into regions
    regions = []
    for idx, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"Segment {idx} must be a dict, got {type(segment).__name__}")

        # Extract required fields
        try:
            start = float(segment[start_key])
            end = float(segment[end_key])
            text = str(segment[text_key])
        except KeyError as e:
            raise ValueError(f"Segment {idx} missing required key: {e}")
        except (ValueError, TypeError) as e:
            raise ValueError(f"Segment {idx} has invalid value: {e}")

        # Validate timing
        if start < 0:
            raise ValueError(f"Segment {idx} has negative start time: {start}")
        if end < start:
            raise ValueError(f"Segment {idx} has end time before start time: {start} > {end}")

        # HTML-escape the text to prevent XSS
        sanitized_text = html.escape(text)

        # Create region
        region = RegionConfig(
            start=start,
            end=end,
            content=sanitized_text,
        )
        regions.append(region)

    return regions
