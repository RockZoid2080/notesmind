"""Ingestion layer smoke test script.

Ingests sample text/markdown content and verifies metadata tagging and chunking strategies.
"""

import os
import tempfile
from ingestion.router import ingest, detect_source_type
from ingestion.chunker import chunk_text, chunk_by_headers, chunk_by_timestamp


def run_smoke_test():
    """Run ingestion smoke tests on local sample content."""
    print("--- Running Ingestion Layer Smoke Test ---")

    # 1. Test source detection
    print("[1/4] Testing source type detection...")
    assert detect_source_type("sample.pdf") == "pdf"
    assert detect_source_type("notes.docx") == "docx"
    assert detect_source_type("summary.md") == "txt_md"
    assert detect_source_type("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "youtube"
    assert detect_source_type("https://example.com/article") == "url"
    print("  [OK] Source detection verified.")

    # 2. Test text/markdown ingestion and chunking
    print("[2/4] Testing Markdown file ingestion and header chunking...")
    sample_md_content = (
        "# Machine Learning Basics\n\n"
        "Machine learning is a field of study in artificial intelligence.\n\n"
        "## Supervised Learning\n\n"
        "Supervised learning uses labeled dataset to train algorithms to classify data or predict outcomes.\n\n"
        "## Unsupervised Learning\n\n"
        "Unsupervised learning uses machine learning algorithms to analyze and cluster unlabeled datasets."
    )

    with tempfile.NamedTemporaryFile("w+", suffix=".md", delete=False, encoding="utf-8") as temp_file:
        temp_file.write(sample_md_content)
        temp_path = temp_file.name

    try:
        segments = ingest(temp_path)
        print(f"  Ingested {len(segments)} raw segment(s).")
        
        # Test character chunking
        char_chunks = chunk_text(segments, chunk_size=100, overlap=20)
        print(f"  Character chunking produced {len(char_chunks)} chunks.")
        
        # Test header chunking
        header_chunks = chunk_by_headers(segments)
        print(f"  Header chunking produced {len(header_chunks)} header chunks.")
        for idx, chunk in enumerate(header_chunks):
            print(f"    Chunk {idx+1}: Location='{chunk['location_identifier']}' | Length={len(chunk['text'])} chars")
            print(f"    Sample: {chunk['text'][:60]}...")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    # 3. Test timestamp chunking on synthetic YouTube captions
    print("[3/4] Testing YouTube timestamp window grouping...")
    synthetic_captions = [
        {"text": "Welcome to lecture one.", "start_seconds": 0.0},
        {"text": "Today we discuss neural networks.", "start_seconds": 15.0},
        {"text": "Neurons take weighted inputs.", "start_seconds": 45.0},
        {"text": "Activation functions introduce non-linearity.", "start_seconds": 70.0},
        {"text": "Backpropagation computes gradients.", "start_seconds": 95.0},
    ]
    raw_yt_segments = [
        {
            "text": cap["text"],
            "source_id": "https://youtube.com/watch?v=sample",
            "title": "Sample Lecture",
            "source_type": "youtube",
            "location_identifier": f"Timestamp {cap['start_seconds']}s",
            "start_seconds": cap["start_seconds"]
        }
        for cap in synthetic_captions
    ]

    yt_chunks = chunk_by_timestamp(raw_yt_segments, window_seconds=60)
    print(f"  Timestamp chunking produced {len(yt_chunks)} windows.")
    for idx, chunk in enumerate(yt_chunks):
        print(f"    Window {idx+1}: Location='{chunk['location_identifier']}' | Text='{chunk['text']}'")

    print("[4/4] Smoke test completed successfully!")


if __name__ == "__main__":
    run_smoke_test()
