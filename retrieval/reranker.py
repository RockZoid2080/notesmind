"""Cross-encoder reranking module.

Uses cross-encoder/ms-marco-MiniLM-L-6-v2 to re-score and re-order top hybrid retrieval candidates.
"""

from typing import Any, Dict, List, Optional
from sentence_transformers import CrossEncoder

_RERANKER_MODEL: Optional[CrossEncoder] = None
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker_model() -> CrossEncoder:
    """Load and return singleton CrossEncoder model instance.

    Returns:
        CrossEncoder: Loaded ms-marco CrossEncoder model.
    """
    global _RERANKER_MODEL
    if _RERANKER_MODEL is None:
        _RERANKER_MODEL = CrossEncoder(RERANKER_MODEL_NAME)
    return _RERANKER_MODEL


def rerank(
    query: str,
    candidates: List[Dict[str, Any]],
    top_n: int = 5
) -> List[Dict[str, Any]]:
    """Re-score candidate chunks against query string using CrossEncoder reranker.

    Args:
        query (str): Search query string.
        candidates (List[Dict[str, Any]]): Hybrid search shortlist candidate chunks.
        top_n (int): Number of top reranked chunks to return. Defaults to 5.

    Returns:
        List[Dict[str, Any]]: Top-n candidates sorted descending by rerank score.
    """
    if not candidates:
        return []

    model = get_reranker_model()
    # Construct (query, passage) pairs for cross-encoder scoring
    pairs = [(query, cand.get("text", "")) for cand in candidates]
    scores = model.predict(pairs)

    scored_candidates: List[Dict[str, Any]] = []
    for idx, score in enumerate(scores):
        cand_copy = candidates[idx].copy()
        cand_copy["rerank_score"] = float(score)
        scored_candidates.append(cand_copy)

    # Sort descending by reranker score
    scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored_candidates[:top_n]
