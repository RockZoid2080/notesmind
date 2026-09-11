"""Unit tests for BM25 search and Reciprocal Rank Fusion."""

from retrieval.hybrid_search import bm25_search, reciprocal_rank_fusion


def test_bm25_search():
    chunks = [
        {"text": "Python is a popular programming language.", "id": "1"},
        {"text": "Reciprocal Rank Fusion combines sparse and dense retrieval.", "id": "2"},
        {"text": "Neural networks use backpropagation algorithms.", "id": "3"}
    ]
    results = bm25_search(chunks, query="Reciprocal Rank Fusion", top_k=2)
    assert len(results) >= 1
    assert results[0]["id"] == "2"
    assert "bm25_score" in results[0]


def test_reciprocal_rank_fusion():
    dense_results = [
        {"text": "Chunk A", "source_id": "doc1", "location_identifier": "Page 1"},
        {"text": "Chunk B", "source_id": "doc1", "location_identifier": "Page 2"}
    ]
    bm25_results = [
        {"text": "Chunk B", "source_id": "doc1", "location_identifier": "Page 2"},
        {"text": "Chunk C", "source_id": "doc1", "location_identifier": "Page 3"}
    ]
    fused = reciprocal_rank_fusion(dense_results, bm25_results, k=60)
    assert len(fused) == 3
    # Chunk B appeared in both lists, so its RRF score should be highest
    assert fused[0]["text"] == "Chunk B"
    assert "rrf_score" in fused[0]
