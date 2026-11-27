"""Chunking strategies module for document text segments.

Includes recursive character-based chunking, header-aware splitting for markdown/docs,
and timestamp-window grouping for video transcripts.
"""

import re
from typing import Any, Dict, List


def chunk_text(
    segments: List[Dict[str, Any]],
    chunk_size: int = 600,
    overlap: int = 100
) -> List[Dict[str, Any]]:
    """Recursive character-based chunking over document text segments.

    Splits text on logical separators (paragraphs, sentences, words) to maintain coherent text blocks.

    Args:
        segments (List[Dict[str, Any]]): List of ingested text segments with metadata.
        chunk_size (int): Preferred maximum character count per chunk. Defaults to 600.
        overlap (int): Character overlap between consecutive chunks. Defaults to 100.

    Returns:
        List[Dict[str, Any]]: List of chunk dicts inheriting metadata from parent segment.
    """
    chunks: List[Dict[str, Any]] = []
    separators = ["\n\n", "\n", ". ", " ", ""]

    for segment in segments:
        text = segment.get("text", "").strip()
        if not text:
            continue

        sub_texts = _recursive_split(text, separators, chunk_size, overlap)
        for idx, sub_text in enumerate(sub_texts):
            chunk_metadata = segment.copy()
            chunk_metadata["text"] = sub_text
            chunk_metadata["chunk_index"] = idx
            chunks.append(chunk_metadata)

    return chunks


def _recursive_split(
    text: str,
    separators: List[str],
    chunk_size: int,
    overlap: int
) -> List[str]:
    """Helper recursive text splitter.

    Args:
        text (str): Input text string.
        separators (List[str]): List of separator strings ordered by priority.
        chunk_size (int): Target maximum length.
        overlap (int): Overlap character count.

    Returns:
        List[str]: List of split text strings.
    """
    if len(text) <= chunk_size or not separators:
        return [text] if text.strip() else []

    separator = separators[0]
    next_separators = separators[1:]

    if separator == "":
        # Hard character cut fallback
        parts = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size - overlap)]
        return [p for p in parts if p.strip()]

    splits = text.split(separator)
    results: List[str] = []
    current_chunk = ""

    for split in splits:
        candidate = (current_chunk + separator + split).strip() if current_chunk else split.strip()

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                results.append(current_chunk)
            
            if len(split) > chunk_size:
                # Recursively split large individual piece with smaller separators
                sub_parts = _recursive_split(split, next_separators, chunk_size, overlap)
                results.extend(sub_parts)
                current_chunk = ""
            else:
                current_chunk = split

    if current_chunk:
        results.append(current_chunk)

    # Apply overlap merging between adjacent splits if needed
    return _apply_overlap(results, chunk_size, overlap)


def _apply_overlap(splits: List[str], chunk_size: int, overlap: int) -> List[str]:
    """Apply overlapping window across split text pieces.

    Args:
        splits (List[str]): Non-overlapping text pieces.
        chunk_size (int): Max chunk size.
        overlap (int): Target overlap size.

    Returns:
        List[str]: Overlapped text chunks.
    """
    if len(splits) <= 1 or overlap <= 0:
        return splits

    overlapped: List[str] = []
    for i in range(len(splits)):
        chunk = splits[i]
        if i > 0:
            prev_suffix = splits[i - 1][-overlap:]
            chunk = (prev_suffix + " " + chunk).strip()
        overlapped.append(chunk)

    return overlapped


def chunk_by_headers(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Header-aware chunking for structured markdown or text documents.

    Splits text on header boundaries (#, ##, ###) while retaining section context.

    Args:
        segments (List[Dict[str, Any]]): List of ingested text segments.

    Returns:
        List[Dict[str, Any]]: List of header-delimited chunk dicts.
    """
    chunks: List[Dict[str, Any]] = []

    for segment in segments:
        text = segment.get("text", "")
        # Regex matching markdown headers (# Header)
        header_pattern = r"(?m)^(#{1,6}\s+.*$)"
        parts = re.split(header_pattern, text)

        current_header = segment.get("location_identifier", "Document Header")
        current_body = ""

        for part in parts:
            part = part.strip()
            if not part:
                continue

            if part.startswith("#"):
                if current_body:
                    chunk_meta = segment.copy()
                    chunk_meta["text"] = current_body
                    chunk_meta["location_identifier"] = current_header
                    chunks.append(chunk_meta)
                    current_body = ""
                current_header = part.lstrip("#").strip()
            else:
                current_body += ("\n\n" if current_body else "") + part

        if current_body:
            chunk_meta = segment.copy()
            chunk_meta["text"] = current_body
            chunk_meta["location_identifier"] = current_header
            chunks.append(chunk_meta)

    return chunks


def _format_seconds_to_timestamp(seconds: float) -> str:
    """Format seconds float into MM:SS or HH:MM:SS string."""
    total_sec = int(seconds)
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def chunk_by_timestamp(
    segments: List[Dict[str, Any]],
    window_seconds: int = 60
) -> List[Dict[str, Any]]:
    """Group YouTube transcript caption segments into time-window blocks (~60 seconds).

    Preserves the start timestamp of each aggregated window in metadata.

    Args:
        segments (List[Dict[str, Any]]): List of YouTube caption segments with 'start_seconds'.
        window_seconds (int): Time duration for each aggregated window in seconds. Defaults to 60.

    Returns:
        List[Dict[str, Any]]: List of timestamp-grouped chunk dicts.
    """
    if not segments:
        return []

    chunks: List[Dict[str, Any]] = []
    current_window_text: List[str] = []
    window_start_seg = segments[0]
    window_start_sec = segments[0].get("start_seconds", 0.0)

    for seg in segments:
        start_sec = seg.get("start_seconds", 0.0)

        if (start_sec - window_start_sec) >= window_seconds and current_window_text:
            # Complete current window
            chunk_meta = window_start_seg.copy()
            timestamp_str = _format_seconds_to_timestamp(window_start_sec)
            
            chunk_meta["text"] = " ".join(current_window_text)
            chunk_meta["location_identifier"] = f"Timestamp {timestamp_str}"
            chunk_meta["start_seconds"] = window_start_sec
            chunks.append(chunk_meta)

            # Start new window
            current_window_text = [seg.get("text", "")]
            window_start_seg = seg
            window_start_sec = start_sec
        else:
            current_window_text.append(seg.get("text", ""))

    if current_window_text:
        chunk_meta = window_start_seg.copy()
        timestamp_str = _format_seconds_to_timestamp(window_start_sec)
        
        chunk_meta["text"] = " ".join(current_window_text)
        chunk_meta["location_identifier"] = f"Timestamp {timestamp_str}"
        chunk_meta["start_seconds"] = window_start_sec
        chunks.append(chunk_meta)

    return chunks
