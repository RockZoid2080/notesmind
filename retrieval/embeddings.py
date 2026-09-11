"""Local embedding model manager using sentence-transformers.

Implements a singleton pattern to load BAAI/bge-small-en-v1.5 once and provide
batch embedding capabilities.
"""

from typing import List, Optional
from sentence_transformers import SentenceTransformer

# Singleton module-level model reference
_EMBEDDING_MODEL: Optional[SentenceTransformer] = None
MODEL_NAME = "BAAI/bge-small-en-v1.5"


def get_embedding_model() -> SentenceTransformer:
    """Load and return the singleton BAAI/bge-small-en-v1.5 SentenceTransformer model instance.

    Returns:
        SentenceTransformer: Loaded embedding model.
    """
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is None:
        _EMBEDDING_MODEL = SentenceTransformer(MODEL_NAME)
    return _EMBEDDING_MODEL


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate dense vector embeddings for a list of text strings.

    Args:
        texts (List[str]): Input text strings to embed.

    Returns:
        List[List[float]]: List of floating-point embedding vectors.
    """
    if not texts:
        return []

    model = get_embedding_model()
    # Normalize embeddings for cosine similarity
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return embeddings.tolist()
