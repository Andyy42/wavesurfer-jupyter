"""Centralized validation utilities for wavesurfer_jupyter.

This module provides consistent validation functions used across the package
to ensure data integrity and provide clear error messages.
"""

from typing import Any

# Maximum reasonable audio duration (24 hours in seconds)
MAX_AUDIO_DURATION = 86400.0


def validate_region_boundaries(
    start: float,
    end: float,
    id_: str,
    max_duration: float = MAX_AUDIO_DURATION
) -> None:
    """Validate region timing boundaries.

    Args:
        start: Start time in seconds.
        end: End time in seconds.
        id_: Region identifier (for error messages).
        max_duration: Maximum allowed end time in seconds. Default: 86400 (24 hours).

    Raises:
        ValueError: If boundaries are invalid.

    Note:
        - Start time must be >= 0
        - End time must be >= start time
        - End time should be within reasonable bounds (< max_duration)
        - Zero-duration regions (start == end) are allowed
    """
    if start < 0:
        raise ValueError(f"Region '{id_}' has negative start time: {start}")

    if end < start:
        raise ValueError(f"Region '{id_}' has end time before start time: start={start}, end={end}")

    if end > max_duration:
        raise ValueError(
            f"Region '{id_}': end time ({end}s) exceeds maximum duration ({max_duration}s)"
        )


def validate_region_id(id_: Any) -> str:
    """Validate and convert region identifier to string.

    Args:
        id_: Region identifier (will be converted to string).

    Returns:
        String representation of the identifier.

    Raises:
        ValueError: If id_ is None or empty string.
    """
    if id_ is None:
        raise ValueError("Region id_ cannot be None")

    id_str = str(id_)
    if not id_str:
        raise ValueError("Region id_ cannot be empty string")

    return id_str


def validate_audio_array_shape(array: Any, array_name: str = "audio_array") -> None:
    """Validate audio array shape and type.

    Args:
        array: Array to validate (should be numpy ndarray).
        array_name: Name of the array for error messages. Default: "audio_array".

    Raises:
        ValueError: If array has invalid shape or type.
        ImportError: If numpy is not available.
    """
    try:
        import numpy as np
    except ImportError:
        raise ImportError(
            "NumPy is required for array validation. Install it with: pip install numpy"
        ) from None

    if not isinstance(array, np.ndarray):
        raise ValueError(f"{array_name} must be a NumPy ndarray, got {type(array).__name__}")

    if array.ndim > 2:
        raise ValueError(f"{array_name} must be 1D or 2D, got {array.ndim}D")

    if array.size == 0:
        raise ValueError(f"{array_name} cannot be empty")


def validate_sample_rate(sample_rate: int) -> None:
    """Validate audio sample rate.

    Args:
        sample_rate: Sample rate in Hz.

    Raises:
        ValueError: If sample rate is invalid.

    Note:
        Valid range is 1000 Hz to 384000 Hz (common audio range).
    """
    if not isinstance(sample_rate, int):
        raise ValueError(f"sample_rate must be an integer, got {type(sample_rate).__name__}")

    if sample_rate < 1000:
        raise ValueError(f"sample_rate must be at least 1000 Hz, got {sample_rate}")

    if sample_rate > 384000:
        raise ValueError(f"sample_rate must be at most 384000 Hz, got {sample_rate}")


def validate_file_exists(file_path: Any, file_type: str = "File") -> None:
    """Validate that a file exists.

    Args:
        file_path: Path to the file (will be converted to Path object).
        file_type: Description of file type for error messages. Default: "File".

    Raises:
        FileNotFoundError: If file does not exist.
    """
    from pathlib import Path

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"{file_type} not found: {path}")


def validate_audio_format(format_str: str) -> str:
    """Validate and normalize audio format string.

    Args:
        format_str: Audio format string (e.g., 'wav', '.wav', 'WAV').

    Returns:
        Normalized format string (lowercase, without leading dot).

    Raises:
        ValueError: If format is not supported.
    """
    # Normalize format
    normalized = format_str.lower().lstrip(".")

    supported_formats = ["wav", "flac", "ogg", "mp3", "m4a"]
    if normalized not in supported_formats:
        raise ValueError(
            f"Unsupported audio format: '{format_str}'. "
            f"Supported formats: {', '.join(supported_formats)}"
        )

    return normalized


def validate_ctm_line(parts: list[str], line_num: int) -> tuple[str, float, float, str, float | None]:
    """Validate and parse a CTM file line.

    CTM format: file-id channel start-time duration word [confidence]

    Args:
        parts: Split line parts.
        line_num: Line number (for error messages).

    Returns:
        Tuple of (file_id, start_time, duration, word, confidence).

    Raises:
        ValueError: If line format is invalid.
    """
    if len(parts) < 5:
        raise ValueError(
            f"Invalid CTM format at line {line_num}: "
            f"Expected at least 5 fields, got {len(parts)}"
        )

    file_id = parts[0]
    # channel = parts[1]  # Not currently used

    try:
        start_time = float(parts[2])
        duration = float(parts[3])
    except ValueError as e:
        raise ValueError(f"Invalid numeric value at line {line_num}: {e}") from e

    word = parts[4]

    # Optional confidence score
    confidence = None
    if len(parts) >= 6:
        try:
            confidence = float(parts[5])
        except ValueError:
            # Confidence field exists but is not a number - ignore it
            pass

    # Validate timing - only duration must be non-negative
    # Note: Negative start times are allowed (may indicate pre-roll in audio)
    if duration < 0:
        raise ValueError(f"Negative duration at line {line_num}: {duration}")

    return file_id, start_time, duration, word, confidence


def validate_json_segment(
    segment: dict,
    idx: int,
    start_key: str,
    end_key: str,
    text_key: str
) -> tuple[float, float, str]:
    """Validate and extract data from a JSON segment.

    Args:
        segment: Dictionary containing segment data.
        idx: Segment index (for error messages).
        start_key: Key name for start time.
        end_key: Key name for end time.
        text_key: Key name for text content.

    Returns:
        Tuple of (start, end, text).

    Raises:
        ValueError: If segment is invalid or missing required keys.
    """
    if not isinstance(segment, dict):
        raise ValueError(f"Segment {idx} must be a dict, got {type(segment).__name__}")

    # Extract required fields
    try:
        start = float(segment[start_key])
        end = float(segment[end_key])
        text = str(segment[text_key])
    except KeyError as e:
        raise ValueError(f"Segment {idx} missing required key: {e}") from e
    except (ValueError, TypeError) as e:
        raise ValueError(f"Segment {idx} has invalid value: {e}") from e

    # Validate timing
    if start < 0:
        raise ValueError(f"Segment {idx} has negative start time: {start}")

    if end < start:
        raise ValueError(f"Segment {idx} has end time before start time: {start} > {end}")

    return start, end, text
