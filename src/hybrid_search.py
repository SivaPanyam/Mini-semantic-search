from typing import Any

from src.bm25 import BM25Retriever
from src.rrf import rrf_merge, weighted_score_fusion


class HybridRetriever:
    """
    Combines dense retrieval and sparse BM25 retrieval
    using Reciprocal Rank Fusion (RRF).

    The dense retriever can be either:
    - the existing ChromaDB VectorStore
    - a test/fake dense retriever

    For real ChromaDB retrieval, query_vector is required.
    For test/fake retrievers that accept the query directly,
    the textual query can be used.
    """

    def __init__(
        self,
        dense_retriever: Any,
        sparse_retriever: BM25Retriever,
        rrf_k: int = 60,
    ):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
        query_vector: list[float] | None = None,
        retrieval_k: int | None = None,
        filter_metadata: dict[str, Any] | None = None,
        fusion_method: str = "rrf",
        alpha: float = 0.5,
    ) -> list[dict[str, Any]]:
        """
        Perform dense + sparse retrieval and merge the results
        using Reciprocal Rank Fusion.

        Parameters
        ----------
        query:
            Original textual query used by BM25.

        top_k:
            Number of final hybrid results.

        query_vector:
            Optional embedding vector for ChromaDB dense search.

        retrieval_k:
            Number of candidates retrieved from each retriever
            before RRF.
        """

        if not query or not query.strip():
            return []

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        if fusion_method not in ("rrf", "weighted"):
            raise ValueError("fusion_method must be 'rrf' or 'weighted'.")

        if retrieval_k is None:
            retrieval_k = max(top_k * 3, 10)

        # -----------------------------------------------------
        # 1. Dense retrieval
        # -----------------------------------------------------

        dense_results = self._dense_search(
            query=query,
            query_vector=query_vector,
            top_k=retrieval_k,
            filter_metadata=filter_metadata,
        )

        # -----------------------------------------------------
        # 2. Sparse retrieval
        # -----------------------------------------------------

        sparse_results = self.sparse_retriever.search(
            query=query,
            top_k=retrieval_k,
            filter_metadata=filter_metadata,
        )

        # -----------------------------------------------------
        # 3. Fusion
        # -----------------------------------------------------

        if fusion_method == "weighted":
            return weighted_score_fusion(
                dense_results=dense_results,
                sparse_results=sparse_results,
                top_k=top_k,
                alpha=alpha,
            )

        return rrf_merge(
            ranked_lists=[
                dense_results,
                sparse_results,
            ],
            top_k=top_k,
            k=self.rrf_k,
        )

    def _dense_search(
        self,
        query: str,
        query_vector: list[float] | None,
        top_k: int,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Execute dense retrieval.

        If query_vector is provided, use the real ChromaDB-style
        interface:

            search(query_vector=query_vector, top_k=top_k)

        Otherwise, support the existing test/fake interface:

            search(query, top_k=top_k)
        """

        # -----------------------------------------------------
        # Real VectorStore / ChromaDB
        # -----------------------------------------------------

        if query_vector is not None:
            kwargs: dict[str, Any] = {
                "query_vector": query_vector,
                "top_k": top_k,
            }
            if filter_metadata is not None:
                kwargs["filter_metadata"] = filter_metadata

            results = self.dense_retriever.search(**kwargs)

            return self._normalize_dense_results(
                results
            )

        # -----------------------------------------------------
        # Existing FakeDenseRetriever / compatible retriever
        # -----------------------------------------------------

        try:
            results = self.dense_retriever.search(
                query,
                top_k=top_k,
            )

        except TypeError:
            # Some dense retrievers may expect a named query.
            results = self.dense_retriever.search(
                query=query,
                top_k=top_k,
            )

        return self._normalize_dense_results(
            results
        )

    @staticmethod
    def _normalize_dense_results(
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Normalize dense retrieval results into the common
        format required by RRF.

        Supports both:

            {"chunk_id": "...", "text": "...", ...}

        and ChromaDB VectorStore output:

            {"id": "...", "content": "...", ...}
        """

        normalized = []

        for rank, result in enumerate(
            results,
            start=1,
        ):
            chunk_id = result.get(
                "chunk_id",
                result.get("id"),
            )

            if not chunk_id:
                raise ValueError(
                    "Dense retrieval result must contain "
                    "'id' or 'chunk_id'."
                )

            # Preserve existing metadata when available.
            metadata = dict(
                result.get("metadata") or {}
            )

            # Add VectorStore metadata if it exists.
            if "title" in result:
                metadata.setdefault(
                    "title",
                    result["title"],
                )

            if "parent_id" in result:
                metadata.setdefault(
                    "parent_id",
                    result["parent_id"],
                )

            if "chunk_index" in result:
                metadata.setdefault(
                    "chunk_index",
                    result["chunk_index"],
                )

            if "word_count" in result:
                metadata.setdefault(
                    "word_count",
                    result["word_count"],
                )

            normalized.append(
                {
                    "chunk_id": chunk_id,
                    "text": result.get(
                        "text",
                        result.get(
                            "content",
                            "",
                        ),
                    ),
                    "metadata": metadata,
                    "similarity_score": result.get(
                        "similarity_score",
                        0.0,
                    ),
                    "rank": rank,
                }
            )

        return normalized