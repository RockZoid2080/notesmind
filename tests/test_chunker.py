"""Unit tests for text chunking functions."""

from ingestion.chunker import chunk_text, chunk_by_headers, chunk_by_timestamp


def test_chunk_text():
    segments = [{
        "text": "Paragraph 1. " * 50,
        "source_id": "test.txt",
        "location_identifier": "Page 1"
    }]
    chunks = chunk_text(segments, chunk_size=200, overlap=30)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 300
        assert chunk["source_id"] == "test.txt"


def test_chunk_by_headers():
    segments = [{
        "text": "# Header 1\n\nBody text 1.\n\n## Header 2\n\nBody text 2.",
        "source_id": "test.md",
        "location_identifier": "Doc Header"
    }]
    chunks = chunk_by_headers(segments)
    assert len(chunks) == 2
    assert chunks[0]["location_identifier"] == "Header 1"
    assert chunks[1]["location_identifier"] == "Header 2"


def test_chunk_by_timestamp():
    segments = [
        {"text": "Part A", "start_seconds": 0.0, "source_id": "yt", "source_type": "youtube", "segment_id": "seg_0"},
        {"text": "Part B", "start_seconds": 30.0, "source_id": "yt", "source_type": "youtube", "segment_id": "seg_1"},
        {"text": "Part C", "start_seconds": 70.0, "source_id": "yt", "source_type": "youtube", "segment_id": "seg_2"},
    ]
    chunks = chunk_by_timestamp(segments, window_seconds=60)
    assert len(chunks) == 2
    assert "Part A" in chunks[0]["text"]
    assert "Part B" in chunks[0]["text"]
    assert "Part C" in chunks[1]["text"]
    assert chunks[0]["start_seconds"] == 0.0
    assert chunks[0]["segment_id"] == "seg_0"
    assert chunks[1]["start_seconds"] == 70.0
    assert chunks[1]["segment_id"] == "seg_2"
