import gc
import shutil
import tempfile
from pathlib import Path
import pytest

from src.vectorstore import VectorStore


@pytest.fixture
def temp_vector_store():
    # Create an isolated temporary directory
    temp_dir = tempfile.mkdtemp()
    store = VectorStore(collection_name="test_collection", persist_directory=temp_dir)

    yield store

    # 1. Stop Chroma system if available to release open connection handles
    if hasattr(store, "client"):
        if hasattr(store.client, "_system"):
            try:
                store.client._system.stop()
            except Exception:
                pass
        del store.client

    # 2. Force garbage collection to release lingering Windows file locks
    gc.collect()

    # 3. Safely cleanup temporary directory with a Windows read-only fallback
    def remove_readonly(func, path, excinfo):
        import os
        import stat
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if Path(temp_dir).exists():
        shutil.rmtree(temp_dir, onerror=remove_readonly)


def test_add_and_search_documents(temp_vector_store):
    sample_docs = [
        {
            "id": "chunk_1",
            "title": "Machine Learning",
            "content": "Supervised and unsupervised learning techniques.",
            "vector": [0.1] * 384,
            "parent_id": "doc_1",
            "chunk_index": 0,
            "word_count": 6
        },
        {
            "id": "chunk_2",
            "title": "Database Systems",
            "content": "Relational databases use SQL queries.",
            "vector": [-0.1] * 384,
            "parent_id": "doc_2",
            "chunk_index": 0,
            "word_count": 5
        }
    ]

    temp_vector_store.add_documents(sample_docs)
    assert temp_vector_store.get_count() == 2

    # Query with vector close to chunk_1
    query_vec = [0.1] * 384
    results = temp_vector_store.search(query_vec, top_k=1)

    assert len(results) == 1
    assert results[0]["id"] == "chunk_1"
    assert results[0]["title"] == "Machine Learning"


def test_search_empty_collection(temp_vector_store):
    """Searching an empty vector store should return an empty list without crashing."""
    assert temp_vector_store.get_count() == 0

    query_vec = [0.1] * 384
    results = temp_vector_store.search(query_vec, top_k=5)

    assert results == []


def test_search_top_k_exceeding_count(temp_vector_store):
    """Requesting more results than available stored vectors should return all stored items."""
    sample_docs = [
        {
            "id": "chunk_1",
            "title": "NLP",
            "content": "Natural language processing.",
            "vector": [0.2] * 384,
            "parent_id": "doc_1",
            "chunk_index": 0,
            "word_count": 3
        }
    ]
    temp_vector_store.add_documents(sample_docs)

    query_vec = [0.2] * 384
    # Ask for 10 results when only 1 exists
    results = temp_vector_store.search(query_vec, top_k=10)

    assert len(results) == 1
    assert results[0]["id"] == "chunk_1"


def test_search_top_k_ordering(temp_vector_store):
    """Ensure top_k correctly limits the output count and returns closest vector first."""
    sample_docs = [
        {
            "id": "chunk_1",
            "title": "Exact Match",
            "content": "Matches vector closely.",
            "vector": [0.5] * 384,
            "parent_id": "doc_1",
            "chunk_index": 0,
            "word_count": 3
        },
        {
            "id": "chunk_2",
            "title": "Distant Match",
            "content": "Further vector distance.",
            "vector": [-0.5] * 384,
            "parent_id": "doc_2",
            "chunk_index": 0,
            "word_count": 3
        },
        {
            "id": "chunk_3",
            "title": "Neutral Match",
            "content": "Zero vector distance.",
            "vector": [0.0] * 384,
            "parent_id": "doc_3",
            "chunk_index": 0,
            "word_count": 3
        }
    ]
    temp_vector_store.add_documents(sample_docs)

    query_vec = [0.5] * 384
    results = temp_vector_store.search(query_vec, top_k=2)

    assert len(results) == 2
    assert results[0]["id"] == "chunk_1"


def test_add_empty_list(temp_vector_store):
    """Adding an empty list of documents should safely do nothing."""
    temp_vector_store.add_documents([])
    assert temp_vector_store.get_count() == 0