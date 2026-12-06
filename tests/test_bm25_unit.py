import pytest

from src.bm25 import BM25Document, BM25Retriever

pytestmark = pytest.mark.unit


def test_bm25_empty_corpus_and_empty_query():
    retriever = BM25Retriever([])
    assert len(retriever) == 0
    assert retriever.search("neural networks") == []

    doc = BM25Document(chunk_id="c1", text="Neural networks", metadata={"parent_id": "d1"})
    retriever2 = BM25Retriever([doc])
    assert retriever2.search("") == []
    assert retriever2.search("   ") == []


def test_bm25_preserves_technical_identifiers():
    docs = [
        BM25Document(chunk_id="c1", text="Error API-500 in auth_service", metadata={"parent_id": "d1"}),
        BM25Document(chunk_id="c2", text="Success HTTP_200 from billing", metadata={"parent_id": "d2"}),
    ]
    retriever = BM25Retriever(docs)
    results = retriever.search("API-500", top_k=5)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "c1"


def test_bm25_filter_metadata_and_add_documents():
    docs = [
        BM25Document(chunk_id="c1", text="Python FastAPI service", metadata={"parent_id": "doc_1"}),
        BM25Document(chunk_id="c2", text="Python Django service", metadata={"parent_id": "doc_2"}),
    ]
    retriever = BM25Retriever(docs)

    filtered = retriever.search("Python", top_k=5, filter_metadata={"parent_id": "doc_2"})
    assert len(filtered) == 1
    assert filtered[0]["chunk_id"] == "c2"

    retriever.add_documents([
        BM25Document(chunk_id="c3", text="Python ChromaDB vector store", metadata={"parent_id": "doc_3"})
    ])
    assert len(retriever) == 3
    res = retriever.search("ChromaDB", top_k=5)
    assert len(res) == 1
    assert res[0]["chunk_id"] == "c3"
