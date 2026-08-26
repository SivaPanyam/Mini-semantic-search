import pytest

from src.bm25 import BM25Document, BM25Retriever
from src.hybrid_search import HybridRetriever


class FakeDenseRetriever:
    """
    Small fake dense retriever used to test the hybrid
    orchestration without requiring a live ChromaDB instance.
    """

    def __init__(self, results):
        self.results = results
        self.last_query = None
        self.last_top_k = None

    def search(
        self,
        query,
        top_k=10,
    ):
        self.last_query = query
        self.last_top_k = top_k

        return self.results[:top_k]


@pytest.mark.integration
def test_hybrid_search_combines_dense_and_sparse_results():
    documents = [
        BM25Document(
            chunk_id="chunk-api",
            text="API-500 authentication failure occurred.",
            metadata={"source": "incident.log"},
        ),
        BM25Document(
            chunk_id="chunk-python",
            text="Python is widely used in machine learning.",
            metadata={"source": "python.md"},
        ),
        BM25Document(
            chunk_id="chunk-database",
            text="PostgreSQL database connection failed.",
            metadata={"source": "database.log"},
        ),
    ]

    bm25 = BM25Retriever(documents)

    dense_results = [
        {
            "chunk_id": "chunk-api",
            "text": "API-500 authentication failure occurred.",
            "metadata": {"source": "incident.log"},
        },
        {
            "chunk_id": "chunk-python",
            "text": "Python is widely used in machine learning.",
            "metadata": {"source": "python.md"},
        },
    ]

    dense = FakeDenseRetriever(dense_results)

    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=bm25,
    )

    results = hybrid.search(
        "API-500 authentication",
        top_k=3,
    )

    assert results
    assert len(results) <= 3

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert "chunk-api" in ids


@pytest.mark.integration
def test_hybrid_search_prioritizes_document_found_by_both():
    documents = [
        BM25Document(
            chunk_id="chunk-api",
            text="API-500 authentication failure occurred.",
            metadata={"source": "incident.log"},
        ),
        BM25Document(
            chunk_id="chunk-python",
            text="Python machine learning.",
            metadata={"source": "python.md"},
        ),
    ]

    bm25 = BM25Retriever(documents)

    dense_results = [
        {
            "chunk_id": "chunk-api",
            "text": "API-500 authentication failure occurred.",
            "metadata": {"source": "incident.log"},
        },
        {
            "chunk_id": "chunk-python",
            "text": "Python machine learning.",
            "metadata": {"source": "python.md"},
        },
    ]

    dense = FakeDenseRetriever(dense_results)

    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=bm25,
    )

    results = hybrid.search(
        "API-500 authentication",
        top_k=2,
    )

    assert results[0]["chunk_id"] == "chunk-api"


@pytest.mark.integration
def test_hybrid_search_preserves_metadata():
    documents = [
        BM25Document(
            chunk_id="chunk-1",
            text="API authentication documentation.",
            metadata={
                "source": "api.pdf",
                "page": 10,
            },
        ),
    ]

    bm25 = BM25Retriever(documents)

    dense = FakeDenseRetriever(
        [
            {
                "chunk_id": "chunk-1",
                "text": "API authentication documentation.",
                "metadata": {
                    "source": "api.pdf",
                    "page": 10,
                },
            }
        ]
    )

    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=bm25,
    )

    results = hybrid.search(
        "API authentication",
        top_k=1,
    )

    assert results[0]["metadata"]["source"] == "api.pdf"
    assert results[0]["metadata"]["page"] == 10


@pytest.mark.integration
def test_hybrid_search_passes_query_to_dense_retriever():
    documents = [
        BM25Document(
            chunk_id="chunk-1",
            text="Python machine learning.",
            metadata={},
        ),
    ]

    bm25 = BM25Retriever(documents)

    dense = FakeDenseRetriever(
        [
            {
                "chunk_id": "chunk-1",
                "text": "Python machine learning.",
                "metadata": {},
            }
        ]
    )

    hybrid = HybridRetriever(
        dense_retriever=dense,
        sparse_retriever=bm25,
    )

    hybrid.search(
        "Python machine learning",
        top_k=1,
    )

    assert dense.last_query == "Python machine learning"