"""Source router and unified metadata annotation module.

Detects document and URL types, dispatches to specific loaders, and attaches a standardized
metadata schema across all source types.
"""

import os
from typing import Any, Dict, List
from ingestion.loader import load_pdf, load_docx, load_text_or_markdown
from ingestion.youtube_loader import load_youtube
from ingestion.url_loader import load_article


def detect_source_type(source: str) -> str:
    """Detect source category based on file extension or URL patterns.

    Args:
        source (str): File path or URL string.

    Returns:
        str: Source type classification ("pdf", "docx", "txt_md", "youtube", or "url").

    Raises:
        ValueError: If source format is unsupported.
    """
    lower_source = source.lower()

    if "youtube.com" in lower_source or "youtu.be" in lower_source:
        return "youtube"

    if lower_source.startswith("http://") or lower_source.startswith("https://"):
        return "url"

    if lower_source.endswith(".pdf"):
        return "pdf"

    if lower_source.endswith(".docx") or lower_source.endswith(".doc"):
        return "docx"

    if lower_source.endswith(".txt") or lower_source.endswith(".md") or lower_source.endswith(".markdown"):
        return "txt_md"

    # Default fallback check for local files
    if os.path.exists(source):
        return "txt_md"

    raise ValueError(f"Unsupported source format or invalid URL: {source}")


def format_seconds_to_timestamp(seconds: float) -> str:
    """Format total seconds into MM:SS or HH:MM:SS timestamp string.

    Args:
        seconds (float): Time duration in seconds.

    Returns:
        str: Formatted timestamp string (e.g., '03:45' or '01:12:30').
    """
    total_sec = int(seconds)
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def ingest(source: str) -> List[Dict[str, Any]]:
    """Route input source to corresponding loader and return unified metadata segments.

    Unified metadata fields per segment:
    - text (str): Content text segment.
    - source_id (str): Unique source identifier (file path or URL).
    - title (str): Readable document/video/article title.
    - source_type (str): 'pdf' | 'docx' | 'txt_md' | 'youtube' | 'url'.
    - location_identifier (str): Specific location ('Page N', 'Section Name', 'MM:SS', or URL).

    Args:
        source (str): Local file path or web URL.

    Returns:
        List[Dict[str, Any]]: List of segment dicts with text and standardized metadata.
    """
    source_type = detect_source_type(source)
    segments: List[Dict[str, Any]] = []

    if source_type == "pdf":
        raw_segments = load_pdf(source)
        title = os.path.basename(source)
        for seg in raw_segments:
            segments.append({
                "text": seg["text"],
                "source_id": source,
                "title": title,
                "source_type": "pdf",
                "location_identifier": f"Page {seg.get('page_number', 1)}"
            })

    elif source_type == "docx":
        raw_segments = load_docx(source)
        title = os.path.basename(source)
        for seg in raw_segments:
            segments.append({
                "text": seg["text"],
                "source_id": source,
                "title": title,
                "source_type": "docx",
                "location_identifier": seg.get("section", "Document Body")
            })

    elif source_type == "txt_md":
        raw_segments = load_text_or_markdown(source)
        title = os.path.basename(source)
        for seg in raw_segments:
            segments.append({
                "text": seg["text"],
                "source_id": source,
                "title": title,
                "source_type": "txt_md",
                "location_identifier": "Full Document"
            })

    elif source_type == "youtube":
        raw_segments = load_youtube(source)
        title = f"YouTube Video ({source})"
        for seg in raw_segments:
            start_sec = seg.get("start_seconds", 0.0)
            timestamp_str = format_seconds_to_timestamp(start_sec)
            segments.append({
                "text": seg["text"],
                "source_id": source,
                "title": title,
                "source_type": "youtube",
                "location_identifier": f"Timestamp {timestamp_str}",
                "start_seconds": start_sec
            })

    elif source_type == "url":
        article_data = load_article(source)
        segments.append({
            "text": article_data["text"],
            "source_id": source,
            "title": article_data["title"],
            "source_type": "url",
            "location_identifier": source
        })

    return segments
