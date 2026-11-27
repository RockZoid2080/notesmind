"""Unit tests for PersistentNumpyCollection vectorstore fallback."""

import os
import shutil
import tempfile
import numpy as np
import pytest
from retrieval.vectorstore import PersistentNumpyCollection


@pytest.fixture
def temp_store_dir():
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_numpy_collection_crud(temp_store_dir):
    store = PersistentNumpyCollection(name="test_col", persist_directory=temp_store_dir)
    assert store.count() == 0

    docs = ["Python programming", "Machine learning", "Database systems"]
    # Mock normalized 4-dim embeddings
    vecs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0]
    ]
    metas = [{"cat": "code"}, {"cat": "ai"}, {"cat": "db"}]
    ids = ["id_1", "id_2", "id_3"]

    store.add(documents=docs, embeddings=vecs, metadatas=metas, ids=ids)
    assert store.count() == 3

    # Query with vector matching "Machine learning"
    query_vec = [[0.0, 1.0, 0.0, 0.0]]
    res = store.query(query_embeddings=query_vec, n_results=2)

    assert len(res["documents"][0]) == 2
    assert res["documents"][0][0] == "Machine learning"
    assert res["metadatas"][0][0]["cat"] == "ai"
    assert pytest.approx(res["distances"][0][0], abs=1e-5) == 0.0


def test_numpy_collection_persistence(temp_store_dir):
    store1 = PersistentNumpyCollection(name="persist_col", persist_directory=temp_store_dir)
    store1.add(
        documents=["Doc 1"],
        embeddings=[[0.5, 0.5, 0.5, 0.5]],
        metadatas=[{"title": "Doc 1"}],
        ids=["id_1"]
    )
    assert store1.count() == 1

    # Reload from disk with new instance
    store2 = PersistentNumpyCollection(name="persist_col", persist_directory=temp_store_dir)
    assert store2.count() == 1
    assert store2.documents[0] == "Doc 1"


def test_numpy_collection_corruption_recovery(temp_store_dir):
    store = PersistentNumpyCollection(name="corrupt_col", persist_directory=temp_store_dir)
    store.add(
        documents=["Doc 1", "Doc 2"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[{}, {}],
        ids=["1", "2"]
    )

    # Corrupt vectors file by saving mismatching shape
    np.save(store.embeddings_file, np.array([[1.0, 0.0]]))  # only 1 vector for 2 docs

    # Reload should detect inconsistency and safely reset
    recovered_store = PersistentNumpyCollection(name="corrupt_col", persist_directory=temp_store_dir)
    assert recovered_store.count() == 0
    assert recovered_store.embeddings is None
