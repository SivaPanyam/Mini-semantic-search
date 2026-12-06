import gc
import os
from pathlib import Path
import shutil
import stat
import tempfile

from fastapi.testclient import TestClient
import pytest

from src.api import create_app
from src.service import KnowledgeService
from src.vectorstore import VectorStore

pytestmark = pytest.mark.integration


class _DeterministicEmbedder:
    dimension = 384

    def embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for token in text.lower().replace("?", "").split():
            idx = hash(token) % self.dimension
            vec[idx] += 1.0
        norm = sum(x * x for x in vec) ** 0.5
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]


@pytest.fixture
def api_client():
    temp_dir = tempfile.mkdtemp(prefix="test_api_chroma_")
    store = VectorStore(collection_name="api_test_collection", persist_directory=temp_dir)
    service = KnowledgeService(
        embedder=_DeterministicEmbedder(),
        vector_store=store,
    )
    app = create_app(service=service)
    with TestClient(app) as client:
        yield client

    if hasattr(store, "client"):
        if hasattr(store.client, "_system"):
            try:
                store.client._system.stop()
            except Exception:
                pass
        del store.client
    gc.collect()

    def _remove_readonly(func, path, excinfo):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if Path(temp_dir).exists():
        shutil.rmtree(temp_dir, onerror=_remove_readonly)


def test_api_health_ingest_search_and_ask(api_client: TestClient):
    # 1. Health check on empty index
    h1 = api_client.get("/health")
    assert h1.status_code == 200
    assert h1.json()["status"] == "ok"
    assert h1.json()["index_count"] == 0

    # 2. Ingest two documents so BM25 IDF and metadata filtering are exercised
    ingest_res = api_client.post(
        "/ingest",
        json={
            "doc_id": "doc_fastapi",
            "title": "FastAPI Guide",
            "content": "FastAPI is a modern async Python web framework with Pydantic validation.",
            "chunk_size": 50,
            "overlap": 10,
        },
    )
    assert ingest_res.status_code == 200
    body = ingest_res.json()
    assert body["doc_id"] == "doc_fastapi"
    assert body["chunks_created"] == 1
    assert body["total_index_count"] == 1

    ingest_res2 = api_client.post(
        "/ingest",
        json={
            "doc_id": "doc_sql",
            "title": "Database Guide",
            "content": "PostgreSQL provides ACID transactions and relational indexing.",
            "chunk_size": 50,
            "overlap": 10,
        },
    )
    assert ingest_res2.status_code == 200
    assert ingest_res2.json()["total_index_count"] == 2

    # 3. Hybrid search
    search_res = api_client.post(
        "/search",
        json={
            "query": "FastAPI Pydantic",
            "top_k": 3,
            "mode": "hybrid",
            "fusion_method": "rrf",
        },
    )
    assert search_res.status_code == 200
    s_body = search_res.json()
    assert s_body["count"] == 2
    assert s_body["results"][0]["chunk_id"] == "doc_fastapi_chunk_0"

    # 4. Ask (RAG + Semantic Cache)
    ask1 = api_client.post(
        "/ask",
        json={"query": "What is FastAPI?", "top_k": 3, "use_llm": False},
    )
    assert ask1.status_code == 200
    a1 = ask1.json()
    assert a1["mode"] == "retrieval_only"
    assert a1["cache_hit"] is False
    assert len(a1["citations"]) >= 1
    assert a1["citations"][0]["chunk_id"] == "doc_fastapi_chunk_0"

    ask2 = api_client.post(
        "/ask",
        json={"query": "What is FastAPI?", "top_k": 3, "use_llm": False},
    )
    assert ask2.status_code == 200
    assert ask2.json()["cache_hit"] is True
