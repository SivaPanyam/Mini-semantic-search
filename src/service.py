from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any
import uuid

from src.bm25 import BM25Document, BM25Retriever
from src.cache import SemanticCache
from src.hybrid_search import HybridRetriever
from src.ingestion import process_document
from src.rag_engine import RAGEngine
from src.vectorstore import VectorStore

if TYPE_CHECKING:
    from src.embeddings import Embedder


class KnowledgeService:
    """
    Unified facade coordinating Embedder, VectorStore, BM25Retriever,
    HybridRetriever, SemanticCache, and RAGEngine.
    """

    def __init__(
        self,
        collection_name: str = "documents_collection",
        persist_directory: str = "data/chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gemini-2.5-flash",
        cache_threshold: float = 0.95,
        embedder: "Embedder | None" = None,
        vector_store: VectorStore | None = None,
        rag_engine: RAGEngine | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        if embedder is None:
            from src.embeddings import Embedder as SentenceEmbedder

            embedder = SentenceEmbedder(model_name=embedding_model)
        self.embedder = embedder
        self.vector_store = vector_store or VectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory,
        )
        self.bm25_retriever = self._build_bm25_from_store()
        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.vector_store,
            sparse_retriever=self.bm25_retriever,
        )
        self.cache = SemanticCache(similarity_threshold=cache_threshold)
        self.rag_engine = rag_engine or RAGEngine(
            embedder=self.embedder,
            retriever=self.hybrid_retriever,
            cache=self.cache,
            model_name=llm_model,
            api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        )

    def _build_bm25_from_store(self) -> BM25Retriever:
        """Synchronize the in-memory BM25 index from persisted ChromaDB chunks."""
        if self.vector_store.get_count() == 0:
            return BM25Retriever([])

        raw = self.vector_store.collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        bm25_docs: list[BM25Document] = []
        for cid, text, meta in zip(ids, docs, metas):
            meta_dict = dict(meta or {})
            title = meta_dict.get("title", "")
            searchable_text = f"{title} {text}".strip() if title else (text or "")
            bm25_docs.append(
                BM25Document(
                    chunk_id=cid,
                    text=searchable_text,
                    metadata=meta_dict,
                )
            )
        return BM25Retriever(bm25_docs)

    def ingest_document(
        self,
        content: str,
        title: str = "Untitled",
        doc_id: str | None = None,
        chunk_size: int = 100,
        overlap: int = 20,
    ) -> dict[str, Any]:
        """
        Chunk, embed, and index a document into both ChromaDB and BM25.
        """
        if not content or not content.strip():
            raise ValueError("Document content cannot be empty.")

        resolved_id = (doc_id or f"doc_{uuid.uuid4().hex[:8]}").strip()
        chunks = process_document(
            doc={"id": resolved_id, "title": title, "content": content},
            chunk_size=chunk_size,
            overlap=overlap,
        )
        if not chunks:
            raise ValueError("Document produced zero valid chunks.")

        # Avoid duplicate IDs in ChromaDB
        existing_ids: set[str] = set()
        if self.vector_store.get_count() > 0:
            existing = self.vector_store.collection.get(include=[])
            existing_ids = set(existing.get("ids") or [])

        new_chunks = [c for c in chunks if c["id"] not in existing_ids]
        if not new_chunks:
            return {
                "doc_id": resolved_id,
                "chunks_created": 0,
                "chunks_skipped": len(chunks),
                "chunk_ids": [],
                "total_index_count": self.vector_store.get_count(),
            }

        vectors = self.embedder.embed_batch([c["content"] for c in new_chunks])
        for chunk, vec in zip(new_chunks, vectors):
            chunk["vector"] = vec

        self.vector_store.add_documents(new_chunks)
        bm25_docs = [
            BM25Document(
                chunk_id=c["id"],
                text=f"{c['title']} {c['content']}".strip(),
                metadata={
                    "parent_id": c["parent_id"],
                    "title": c["title"],
                    "chunk_index": c["chunk_index"],
                    "word_count": c["word_count"],
                },
            )
            for c in new_chunks
        ]
        self.bm25_retriever.add_documents(bm25_docs)
        self.cache.clear()

        return {
            "doc_id": resolved_id,
            "chunks_created": len(new_chunks),
            "chunks_skipped": len(chunks) - len(new_chunks),
            "chunk_ids": [c["id"] for c in new_chunks],
            "total_index_count": self.vector_store.get_count(),
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        fusion_method: str = "rrf",
        alpha: float = 0.5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Run 'hybrid', 'dense', or 'sparse' search.
        """
        if not query or not query.strip():
            return []
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if mode not in ("hybrid", "dense", "sparse"):
            raise ValueError("mode must be 'hybrid', 'dense', or 'sparse'.")

        if mode == "sparse":
            return self.bm25_retriever.search(
                query=query,
                top_k=top_k,
                filter_metadata=filter_metadata,
            )

        query_vector = self.embedder.embed_text(query)
        if mode == "dense":
            dense_raw = self.vector_store.search(
                query_vector=query_vector,
                top_k=top_k,
                filter_metadata=filter_metadata,
            )
            return self.hybrid_retriever._normalize_dense_results(dense_raw)

        return self.hybrid_retriever.search(
            query=query,
            top_k=top_k,
            query_vector=query_vector,
            filter_metadata=filter_metadata,
            fusion_method=fusion_method,
            alpha=alpha,
        )

    def ask(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
        fusion_method: str = "rrf",
        alpha: float = 0.5,
        use_cache: bool = True,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        return self.rag_engine.ask(
            query=query,
            top_k=top_k,
            filter_metadata=filter_metadata,
            fusion_method=fusion_method,
            alpha=alpha,
            use_cache=use_cache,
            use_llm=use_llm,
        )

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "index_count": self.vector_store.get_count(),
            "bm25_count": len(self.bm25_retriever),
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedder.dimension,
            "llm_available": self.rag_engine.llm_available,
            "llm_model": self.rag_engine.model_name,
            "cache": self.cache.stats(),
        }
