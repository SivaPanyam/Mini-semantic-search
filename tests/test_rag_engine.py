import pytest

from src.bm25 import BM25Document, BM25Retriever
from src.cache import SemanticCache
from src.eval import evaluate_retriever, hit_rate_at_k, reciprocal_rank
from src.hybrid_search import HybridRetriever
from src.rag_engine import RAGEngine
from src.rrf import weighted_score_fusion

pytestmark = pytest.mark.unit


class _StubEmbedder:
    dimension = 4

    def embed_text(self, text: str) -> list[float]:
        t = text.lower()
        if "sql" in t or "acid" in t:
            return [1.0, 0.0, 0.0, 0.0]
        if "neural" in t or "backprop" in t:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]


class _StubDenseRetriever:
    def __init__(self, docs: list[dict]):
        self.docs = docs

    def search(self, query_vector: list[float], top_k: int = 5, filter_metadata=None):
        results = []
        for d in self.docs:
            if filter_metadata and not all(d.get(k) == v for k, v in filter_metadata.items()):
                continue
            sim = sum(a * b for a, b in zip(query_vector, d["vector"]))
            results.append({
                "id": d["id"],
                "content": d["content"],
                "title": d["title"],
                "parent_id": d["parent_id"],
                "chunk_index": 0,
                "similarity_score": sim,
            })
        results.sort(key=lambda x: x["similarity_score"], reverse=True)
        return results[:top_k]


def _build_rag(generate_fn=None, api_key="", min_confidence=0.20):
    docs = [
        {
            "id": "doc_6_chunk_0",
            "parent_id": "doc_6",
            "title": "Database Systems",
            "content": "Relational databases guarantee ACID properties and SQL indexing.",
            "vector": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "id": "doc_2_chunk_0",
            "parent_id": "doc_2",
            "title": "Deep Learning",
            "content": "Backpropagation computes gradients for neural network optimization.",
            "vector": [0.0, 1.0, 0.0, 0.0],
        },
    ]
    bm25 = BM25Retriever([
        BM25Document(chunk_id=d["id"], text=f"{d['title']} {d['content']}", metadata={"parent_id": d["parent_id"], "title": d["title"]})
        for d in docs
    ])
    hybrid = HybridRetriever(dense_retriever=_StubDenseRetriever(docs), sparse_retriever=bm25)
    return RAGEngine(
        embedder=_StubEmbedder(),
        retriever=hybrid,
        cache=SemanticCache(similarity_threshold=0.95),
        api_key=api_key,
        min_confidence=min_confidence,
        generate_fn=generate_fn,
    )


def test_rag_retrieval_only_fallback_and_cache():
    rag = _build_rag(generate_fn=None, api_key="")
    assert rag.llm_available is False

    res1 = rag.ask("Explain ACID properties in SQL", top_k=2)
    assert res1["mode"] == "retrieval_only"
    assert res1["cache_hit"] is False
    assert "doc_6_chunk_0" in res1["answer"]
    assert len(res1["citations"]) >= 1

    # Second identical query should hit semantic cache
    res2 = rag.ask("Explain ACID properties in SQL", top_k=2)
    assert res2["cache_hit"] is True
    assert res2["cache_similarity"] == 1.0
    assert res2["latency_ms"]["retrieval_ms"] == 0.0


def test_rag_llm_synthesized_with_citations():
    def fake_llm(system_instruction: str, prompt: str) -> str:
        assert "ONLY using the provided context" in system_instruction
        return "Backpropagation computes gradients for optimization [doc_2_chunk_0]."

    rag = _build_rag(generate_fn=fake_llm)
    assert rag.llm_available is True

    res = rag.ask("How does backprop work?", top_k=2, use_cache=False)
    assert res["mode"] == "llm_synthesized"
    assert res["citations"][0]["chunk_id"] == "doc_2_chunk_0"


def test_rag_low_confidence_fallback():
    rag = _build_rag(generate_fn=None, api_key="", min_confidence=0.9)
    res = rag.ask("quantum entanglement", top_k=2)
    assert res["mode"] == "low_confidence_fallback"


def test_weighted_score_fusion_and_eval_metrics():
    dense = [
        {"chunk_id": "c1", "text": "a", "similarity_score": 0.9},
        {"chunk_id": "c2", "text": "b", "similarity_score": 0.4},
    ]
    sparse = [
        {"chunk_id": "c2", "text": "b", "score": 8.0},
        {"chunk_id": "c1", "text": "a", "score": 2.0},
    ]
    merged = weighted_score_fusion(dense, sparse, top_k=2, alpha=0.8)
    assert len(merged) == 2
    assert merged[0]["chunk_id"] == "c1"
    assert "fused_score" in merged[0]

    assert hit_rate_at_k(["doc_2", "doc_1"], ["doc_1"], k=1) == 0.0
    assert hit_rate_at_k(["doc_2", "doc_1"], ["doc_1"], k=2) == 1.0
    assert reciprocal_rank(["doc_2", "doc_1"], ["doc_1"]) == 0.5

    report = evaluate_retriever(
        [{"query": "q1", "expected_parent_ids": ["doc_1"]}],
        lambda q, k: [{"chunk_id": "doc_1_chunk_0", "metadata": {"parent_id": "doc_1"}}],
    )
    assert report["hit_rate"]["@1"] == 1.0
    assert report["mrr"] == 1.0
