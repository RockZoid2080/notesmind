"""Unit tests for document loaders and source router."""

import os
import tempfile
import pytest
from ingestion.router import detect_source_type, ingest
from ingestion.loader import load_text_or_markdown
from ingestion.youtube_loader import extract_youtube_video_id


def test_detect_source_type():
    assert detect_source_type("lecture.pdf") == "pdf"
    assert detect_source_type("notes.docx") == "docx"
    assert detect_source_type("article.md") == "txt_md"
    assert detect_source_type("https://www.youtube.com/watch?v=12345678901") == "youtube"
    assert detect_source_type("https://youtu.be/12345678901") == "youtube"
    assert detect_source_type("https://example.com/blog") == "url"


def test_extract_youtube_video_id():
    assert extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("https://www.youtube.com/live/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    with pytest.raises(ValueError):
        extract_youtube_video_id("https://example.com/not-a-youtube-video")


def test_load_text_or_markdown():
    with tempfile.NamedTemporaryFile("w+", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("Hello world notes!")
        temp_path = tf.name

    try:
        segments = load_text_or_markdown(temp_path)
        assert len(segments) == 1
        assert segments[0]["text"] == "Hello world notes!"
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def test_ingest_markdown():
    with tempfile.NamedTemporaryFile("w+", suffix=".md", delete=False, encoding="utf-8") as tf:
        tf.write("# Section Title\n\nContent paragraph.")
        temp_path = tf.name

    try:
        segments = ingest(temp_path)
        assert len(segments) == 1
        assert segments[0]["source_type"] == "txt_md"
        assert "Section Title" in segments[0]["text"]
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
