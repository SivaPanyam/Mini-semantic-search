from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any, Callable

DEFAULT_DATA_PATH = "data/chunked_documents.json"

# Curated benchmark queries mapped to expected parent_id(s)
EVAL_QUERIES: list[dict[str, Any]] = [
    {"query": "perceptrons and activation functions", "expected_parent_ids": ["doc_1"]},
    {"query": "how neural networks optimize weights via gradient descent", "expected_parent_ids": ["doc_2"]},
    {"query": "decision trees and SVMs", "expected_parent_ids": ["doc_3"]},
    {"query": "TF-IDF tokenization bag of words", "expected_parent_ids": ["doc_4"]},
    {"query": "image classification with convolutional networks", "expected_parent_ids": ["doc_5"]},
    {"query": "ACID properties and SQL indexing", "expected_parent_ids": ["doc_6"]},
    {"query": "REST APIs HTTP client-server backend", "expected_parent_ids": ["doc_7"]},
    {"query": "Q-learning and Markov decision processes", "expected_parent_ids": ["doc_8"]},
    {"query": "linked lists graphs and time complexity", "expected_parent_ids": ["doc_9"]},
    {"query": "Docker Kubernetes serverless containers", "expected_parent_ids": ["doc_10"]},
    {"query": "backpropagation deep network optimization", "expected_parent_ids": ["doc_2"]},
    {"query": "supervised vs unsupervised learning", "expected_parent_ids": ["doc_3"]},
]


def _extract_parent_id(result: dict[str, Any]) -> str:
    meta = result.get("metadata") or {}
    if "parent_id" in meta and meta["parent_id"]:
        return str(meta["parent_id"])
    if "parent_id" in result and result["parent_id"]:
        return str(result["parent_id"])
    chunk_id = str(result.get("chunk_id") or result.get("id") or "")
    return chunk_id.split("_chunk_")[0] if "_chunk_" in chunk_id else chunk_id


def hit_rate_at_k(
    retrieved_parent_ids: list[str],
    expected_parent_ids: list[str],
    k: int,
) -> float:
    """Return 1.0 if any expected parent_id appears in top-k, else 0.0."""
    if k <= 0 or not expected_parent_ids:
        return 0.0
    expected = set(expected_parent_ids)
    return 1.0 if any(pid in expected for pid in retrieved_parent_ids[:k]) else 0.0


def reciprocal_rank(
    retrieved_parent_ids: list[str],
    expected_parent_ids: list[str],
    k: int | None = None,
) -> float:
    """Return 1 / rank of the first relevant result (1-indexed), or 0.0."""
    if not expected_parent_ids:
        return 0.0
    expected = set(expected_parent_ids)
    candidates = retrieved_parent_ids[:k] if k is not None else retrieved_parent_ids
    for rank, pid in enumerate(candidates, start=1):
        if pid in expected:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    queries: list[dict[str, Any]],
    search_fn: Callable[[str, int], list[dict[str, Any]]],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """
    Evaluate a retrieval function across `queries` and return Hit Rate @ K and MRR.
    """
    if not queries:
        return {"num_queries": 0, "hit_rate": {}, "mrr": 0.0}

    max_k = max(k_values)
    hit_totals = {k: 0.0 for k in k_values}
    rr_total = 0.0

    for item in queries:
        results = search_fn(item["query"], max_k)
        parent_ids = [_extract_parent_id(r) for r in results]
        expected = item["expected_parent_ids"]

        for k in k_values:
            hit_totals[k] += hit_rate_at_k(parent_ids, expected, k)
        rr_total += reciprocal_rank(parent_ids, expected, k=max_k)

    n = len(queries)
    return {
        "num_queries": n,
        "hit_rate": {f"@{k}": round(hit_totals[k] / n, 4) for k in k_values},
        "mrr": round(rr_total / n, 4),
    }


def run_benchmark(data_path: str = DEFAULT_DATA_PATH) -> dict[str, Any]:
    """
    Run Dense, BM25, and Hybrid (RRF) benchmarks on an isolated temp ChromaDB index.
    """
    from src.bm25 import BM25Document, BM25Retriever
    from src.embeddings import Embedder
    from src.hybrid_search import HybridRetriever
    from src.vectorstore import VectorStore

    with open(data_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embedder = Embedder()

    # Ensure vectors exist
    missing_vec = [c for c in chunks if "vector" not in c]
    if missing_vec:
        vecs = embedder.embed_batch([c["content"] for c in missing_vec])
        for c, v in zip(missing_vec, vecs):
            c["vector"] = v

    temp_dir = tempfile.mkdtemp(prefix="eval_chroma_")
    store: VectorStore | None = None
    try:
        store = VectorStore(collection_name="eval_collection", persist_directory=temp_dir)
        store.add_documents(chunks)

        bm25_docs = [
            BM25Document(
                chunk_id=c["id"],
                text=f"{c['title']} {c['content']}",
                metadata={
                    "parent_id": c["parent_id"],
                    "title": c["title"],
                    "chunk_index": c["chunk_index"],
                    "word_count": c["word_count"],
                },
            )
            for c in chunks
        ]
        bm25 = BM25Retriever(bm25_docs)
        hybrid = HybridRetriever(dense_retriever=store, sparse_retriever=bm25)

        dense_metrics = evaluate_retriever(
            EVAL_QUERIES,
            lambda q, k: store.search(embedder.embed_text(q), top_k=k),
        )
        sparse_metrics = evaluate_retriever(
            EVAL_QUERIES,
            lambda q, k: bm25.search(query=q, top_k=k),
        )
        hybrid_metrics = evaluate_retriever(
            EVAL_QUERIES,
            lambda q, k: hybrid.search(
                query=q,
                top_k=k,
                query_vector=embedder.embed_text(q),
            ),
        )

        mrr_uplift_abs = round(hybrid_metrics["mrr"] - dense_metrics["mrr"], 4)
        mrr_uplift_pct = (
            round((mrr_uplift_abs / dense_metrics["mrr"]) * 100.0, 2)
            if dense_metrics["mrr"] > 0
            else 0.0
        )

        return {
            "corpus_chunks": len(chunks),
            "num_queries": len(EVAL_QUERIES),
            "dense": dense_metrics,
            "sparse": sparse_metrics,
            "hybrid_rrf": hybrid_metrics,
            "uplift_hybrid_vs_dense": {
                "mrr_delta": mrr_uplift_abs,
                "mrr_pct": mrr_uplift_pct,
                "hit_rate_at_1_delta": round(
                    hybrid_metrics["hit_rate"]["@1"] - dense_metrics["hit_rate"]["@1"], 4
                ),
            },
        }
    finally:
        if store is not None and hasattr(store, "client"):
            if hasattr(store.client, "_system"):
                try:
                    store.client._system.stop()
                except Exception:
                    pass
            del store.client
        gc.collect()

        def _remove_readonly(func: Any, path: str, excinfo: Any) -> None:
            os.chmod(path, stat.S_IWRITE)
            func(path)

        if Path(temp_dir).exists():
            shutil.rmtree(temp_dir, onerror=_remove_readonly)


def main() -> None:
    report = run_benchmark()
    print("\n" + "=" * 72)
    print("HYBRID RAG RETRIEVAL BENCHMARK")
    print("=" * 72)
    print(f"Corpus Chunks : {report['corpus_chunks']}")
    print(f"Eval Queries  : {report['num_queries']}")
    print("-" * 72)
    print(f"{'Retriever':<18} {'Hit@1':<10} {'Hit@3':<10} {'Hit@5':<10} {'MRR':<10}")
    print("-" * 72)
    for label, key in [("Dense Only", "dense"), ("BM25 Only", "sparse"), ("Hybrid (RRF)", "hybrid_rrf")]:
        m = report[key]
        hr = m["hit_rate"]
        print(f"{label:<18} {hr['@1']:<10.4f} {hr['@3']:<10.4f} {hr['@5']:<10.4f} {m['mrr']:<10.4f}")
    print("-" * 72)
    uplift = report["uplift_hybrid_vs_dense"]
    print(
        f"Hybrid vs Dense MRR Uplift: {uplift['mrr_delta']:+.4f} ({uplift['mrr_pct']:+.2f}%) | "
        f"Hit@1 Delta: {uplift['hit_rate_at_1_delta']:+.4f}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
