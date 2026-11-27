"""Hybrid retrieval module combining BM25 keyword search and dense vector search.

Merges sparse and dense search results using Reciprocal Rank Fusion (RRF).
"""

import re
from typing import Any, Dict, List, Optional
from rank_bm25 import BM25Okapi
from config.logging_config import get_logger

logger = get_logger(__name__)

# Module-level cache for BM25 index to avoid rebuilding on every query
_bm25_cache: Dict[str, Any] = {
    "hash": None,
    "index": None,
    "num_chunks": 0,
}


def clear_bm25_cache() -> None:
    """Clear the cached BM25 index."""
    _bm25_cache["hash"] = None
    _bm25_cache["index"] = None
    _bm25_cache["num_chunks"] = 0


def _get_or_build_bm25(chunks: List[Dict[str, Any]]) -> BM25Okapi:
    """Return cached BM25 index, rebuilding only when chunk corpus changes."""
    corpus_signature = (
        len(chunks),
        tuple(chunk.get("text", "")[:64] for chunk in chunks)
    )
    signature_hash = hash(corpus_signature)

    if _bm25_cache["hash"] != signature_hash or _bm25_cache["index"] is None:
        logger.info("Building BM25 index for %d chunks", len(chunks))
        tokenized_corpus = [_tokenize(chunk.get("text", "")) for chunk in chunks]
        _bm25_cache["index"] = BM25Okapi(tokenized_corpus)
        _bm25_cache["hash"] = signature_hash
        _bm25_cache["num_chunks"] = len(chunks)

    return _bm25_cache["index"]


def _tokenize(text: str) -> List[str]:
    """Tokenize text string into lowercased alphanumeric word tokens for BM25 indexing.

    Args:
        text (str): Input text string.

    Returns:
        List[str]: Tokenized words.
    """
    return re.findall(r"\w+", text.lower())


def bm25_search(
    chunks: List[Dict[str, Any]],
    query: str,
    top_k: int = 20
) -> List[Dict[str, Any]]:
    """Perform BM25 keyword search across document chunks.

    Args:
        chunks (List[Dict[str, Any]]): List of all indexed chunk dictionaries in corpus.
        query (str): Search query string.
        top_k (int): Maximum number of top keyword matches to return. Defaults to 20.

    Returns:
        List[Dict[str, Any]]: Top-k BM25 ranked chunks annotated with 'bm25_score'.
    """
    if not chunks:
        return []

    bm25 = _get_or_build_bm25(chunks)

    query_tokens = _tokenize(query)
    if not query_tokens:
        return chunks[:top_k]

    scores = bm25.get_scores(query_tokens)
    scored_chunks: List[Dict[str, Any]] = []

    for idx, score in enumerate(scores):
        if score > 0.0:  # Only include chunks with non-zero match score
            chunk_copy = chunks[idx].copy()
            chunk_copy["bm25_score"] = float(score)
            scored_chunks.append(chunk_copy)

    # Sort descending by BM25 score
    scored_chunks.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored_chunks[:top_k]


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    k: int = 60
) -> List[Dict[str, Any]]:
    """Merge ranked candidate lists from dense vector search and BM25 search via RRF.

    RRF formula: score(d) = sum(1 / (k + rank(d))) for each search method list.

    Args:
        dense_results (List[Dict[str, Any]]): Ranked chunks from dense search.
        bm25_results (List[Dict[str, Any]]): Ranked chunks from BM25 search.
        k (int): Smoothing constant in RRF formula. Defaults to 60.

    Returns:
        List[Dict[str, Any]]: Fused list of unique chunk dicts ordered by descending RRF score.
    """
    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}

    # Helper to generate content signature key
    def get_chunk_key(chunk: Dict[str, Any]) -> str:
        text = chunk.get("text", "")
        source = chunk.get("source_id", "")
        loc = chunk.get("location_identifier", "")
        return f"{source}::{loc}::{text[:100]}"

    # Accumulate dense ranks
    for rank, chunk in enumerate(dense_results):
        key = get_chunk_key(chunk)
        chunk_map[key] = chunk
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank + 1))

    # Accumulate BM25 ranks
    for rank, chunk in enumerate(bm25_results):
        key = get_chunk_key(chunk)
        chunk_map[key] = chunk
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank + 1))

    # Sort items by combined RRF score
    sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    
    fused_results: List[Dict[str, Any]] = []
    for key in sorted_keys:
        merged_chunk = chunk_map[key].copy()
        merged_chunk["rrf_score"] = rrf_scores[key]
        fused_results.append(merged_chunk)

    return fused_results


def hybrid_search(
    collection: Any,
    chunks: List[Dict[str, Any]],
    query: str,
    top_k: int = 20
) -> List[Dict[str, Any]]:
    """Orchestrate hybrid retrieval: run dense and BM25 searches and fuse ranks using RRF.

    Args:
        collection (Any): Active Chroma collection for dense vector retrieval.
        chunks (List[Dict[str, Any]]): Complete list of in-memory chunk dicts for BM25 indexing.
        query (str): Search query text.
        top_k (int): Number of top fused results to return. Defaults to 20.

    Returns:
        List[Dict[str, Any]]: Top-k fused candidate chunks.
    """
    # 1. Execute dense vector search
    from retrieval.vectorstore import dense_search
    dense_candidates = dense_search(collection, query, top_k=top_k)

    # 2. Execute BM25 keyword search
    bm25_candidates = bm25_search(chunks, query, top_k=top_k)

    # 3. Apply Reciprocal Rank Fusion
    fused_candidates = reciprocal_rank_fusion(dense_candidates, bm25_candidates, k=60)

    return fused_candidates[:top_k]
