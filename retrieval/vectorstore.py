"""Vector store management module supporting ChromaDB and persistent NumPy vector fallback.

Handles disk-persisted vector store operations, chunk embedding insertion,
and dense vector similarity search with full fallback resilience.
"""

import json
import os
import uuid
from typing import Any, Dict, List, Optional
import numpy as np

from config.logging_config import get_logger

logger = get_logger(__name__)

# Try importing ChromaDB; fallback to persistent NumPy store if unavailable
try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False


class PersistentNumpyCollection:
    """Lightweight disk-persisted vector collection using NumPy cosine similarity.

    Provides a ChromaDB-compatible interface (count, add, query) without C++ build tool dependencies.
    """

    def __init__(self, name: str, persist_directory: str):
        self.name = name
        self.persist_directory = persist_directory
        self.store_file = os.path.join(persist_directory, f"{name}_store.json")
        self.embeddings_file = os.path.join(persist_directory, f"{name}_vectors.npy")
        
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.ids: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

        self._load()

    def _load(self):
        """Load stored vectors and metadata from disk."""
        os.makedirs(self.persist_directory, exist_ok=True)
        if os.path.exists(self.store_file) and os.path.exists(self.embeddings_file):
            try:
                with open(self.store_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.documents = data.get("documents", [])
                    self.metadatas = data.get("metadatas", [])
                    self.ids = data.get("ids", [])
                self.embeddings = np.load(self.embeddings_file)
                num_vecs = self.embeddings.shape[0] if self.embeddings is not None else 0
                if len(self.documents) != num_vecs:
                    logger.warning(
                        "NumPy store data inconsistency (%d docs vs %d vectors). Resetting store.",
                        len(self.documents),
                        num_vecs
                    )
                    self.documents, self.metadatas, self.ids = [], [], []
                    self.embeddings = None
            except Exception as exc:
                logger.warning("Failed to load NumPy vector store: %s", exc)
                self.documents, self.metadatas, self.ids = [], [], []
                self.embeddings = None

    def _save(self):
        """Persist vectors and metadata to disk."""
        os.makedirs(self.persist_directory, exist_ok=True)
        with open(self.store_file, "w", encoding="utf-8") as f:
            json.dump({
                "documents": self.documents,
                "metadatas": self.metadatas,
                "ids": self.ids
            }, f, indent=2)

        if self.embeddings is not None:
            np.save(self.embeddings_file, self.embeddings)

    def count(self) -> int:
        """Return total document count in collection."""
        return len(self.documents)

    def add(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        ids: List[str]
    ):
        """Add new documents, embeddings, and metadata to collection."""
        new_vecs = np.array(embeddings, dtype=np.float32)
        if self.embeddings is None or len(self.embeddings) == 0:
            self.embeddings = new_vecs
        else:
            self.embeddings = np.vstack([self.embeddings, new_vecs])

        self.documents.extend(documents)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)
        self._save()

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int,
        include: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Query top n_results by cosine similarity distance."""
        if self.embeddings is None or len(self.documents) == 0:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

        query_vec = np.array(query_embeddings[0], dtype=np.float32)
        # Ensure normalization for robust cosine similarity
        emb_norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        emb_norms[emb_norms == 0] = 1.0
        normalized_embeddings = self.embeddings / emb_norms

        q_norm = float(np.linalg.norm(query_vec))
        normalized_q = query_vec / (q_norm if q_norm > 0 else 1.0)

        scores = np.dot(normalized_embeddings, normalized_q)
        distances = 1.0 - scores

        top_indices = np.argsort(distances)[:n_results]

        res_docs = [self.documents[idx] for idx in top_indices]
        res_meta = [self.metadatas[idx] for idx in top_indices]
        res_dists = [float(distances[idx]) for idx in top_indices]

        return {
            "documents": [res_docs],
            "metadatas": [res_meta],
            "distances": [res_dists]
        }


def get_or_create_collection(
    name: str = "notesmind",
    persist_directory: str = ".chroma"
) -> Any:
    """Initialize or retrieve a disk-persisted vector collection.

    Args:
        name (str): Collection identifier name. Defaults to 'notesmind'.
        persist_directory (str): Disk path directory for data storage. Defaults to '.chroma'.

    Returns:
        Collection instance (ChromaDB or PersistentNumpyCollection).
    """
    os.makedirs(persist_directory, exist_ok=True)
    if HAS_CHROMADB:
        try:
            client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
            return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
        except Exception as exc:
            logger.warning(
                "ChromaDB initialization failed, falling back to NumPy store: %s", exc
            )

    return PersistentNumpyCollection(name=name, persist_directory=persist_directory)


def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize metadata dict values to primitive types.

    Args:
        metadata (Dict[str, Any]): Raw chunk metadata dict.

    Returns:
        Dict[str, Any]: Sanitized metadata dict.
    """
    clean_meta: Dict[str, Any] = {}
    for key, value in metadata.items():
        if key == "text":
            continue
        if value is None:
            clean_meta[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            clean_meta[key] = value
        else:
            clean_meta[key] = str(value)
    return clean_meta


def add_chunks(collection: Any, chunks: List[Dict[str, Any]]) -> List[str]:
    """Embed and store chunk dictionaries into vector collection.

    Args:
        collection (Any): Vector collection instance.
        chunks (List[Dict[str, Any]]): List of chunk dictionaries containing 'text' and metadata.

    Returns:
        List[str]: List of generated item IDs added to collection.
    """
    if not chunks:
        return []

    from retrieval.embeddings import embed_texts
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)
    
    ids: List[str] = [str(uuid.uuid4()) for _ in chunks]
    metadatas: List[Dict[str, Any]] = [_sanitize_metadata(chunk) for chunk in chunks]

    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    return ids


def dense_search(
    collection: Any,
    query: str,
    top_k: int = 20
) -> List[Dict[str, Any]]:
    """Perform dense vector similarity search over stored chunks.

    Args:
        collection (Any): Active collection instance.
        query (str): Search query string.
        top_k (int): Number of top vector matches to retrieve. Defaults to 20.

    Returns:
        List[Dict[str, Any]]: Retrieved chunk dicts with distance metrics and metadata.
    """
    if collection.count() == 0:
        return []

    from retrieval.embeddings import embed_texts
    query_embedding = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks: List[Dict[str, Any]] = []
    if not results or "documents" not in results or not results["documents"]:
        return []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(documents)
    distances = results["distances"][0] if results.get("distances") else [0.0] * len(documents)

    for doc, meta, dist in zip(documents, metadatas, distances):
        chunk_dict = meta.copy()
        chunk_dict["text"] = doc
        chunk_dict["dense_distance"] = float(dist)
        chunk_dict["dense_similarity"] = max(0.0, 1.0 - float(dist))
        retrieved_chunks.append(chunk_dict)

    return retrieved_chunks
