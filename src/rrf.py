from typing import Any


def rrf_merge(
    ranked_lists: list[list[dict[str, Any]]],
    top_k: int = 10,
    k: int = 60,
) -> list[dict[str, Any]]:
    """
    Merge multiple ranked retrieval results using
    Reciprocal Rank Fusion (RRF).

    RRF formula:

        RRF_score(d) = Σ 1 / (k + rank)

    where:
        d    = document/chunk
        rank = position of the document in a retriever's results
        k    = ranking constant, normally 60

    Parameters
    ----------
    ranked_lists:
        Ranked result lists from different retrievers.

        Example:
            [
                dense_results,
                bm25_results,
            ]

    top_k:
        Maximum number of final results.

    k:
        RRF constant. Standard value is 60.

    Returns
    -------
    list[dict[str, Any]]
        Unified ranked results containing:

        - chunk_id
        - original result fields
        - rrf_score
        - final rank
    """

    if top_k <= 0:
        return []

    if k <= 0:
        raise ValueError(
            "RRF k must be greater than zero."
        )

    scores: dict[str, float] = {}

    documents: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------
    # Process every retriever's ranked results
    # ---------------------------------------------------------

    for ranked_list in ranked_lists:

        for rank, result in enumerate(
            ranked_list,
            start=1,
        ):
            chunk_id = result.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    "Every retrieval result must contain "
                    "'chunk_id'."
                )

            # -------------------------------------------------
            # RRF contribution
            #
            # rank 1:
            #     1 / (60 + 1)
            #
            # rank 2:
            #     1 / (60 + 2)
            # -------------------------------------------------

            contribution = 1.0 / (k + rank)

            scores[chunk_id] = (
                scores.get(chunk_id, 0.0)
                + contribution
            )

            # Keep the first complete representation of
            # the document while preserving component scores.
            if chunk_id not in documents:
                documents[chunk_id] = dict(result)
            else:
                if "similarity_score" in result and "similarity_score" not in documents[chunk_id]:
                    documents[chunk_id]["similarity_score"] = result["similarity_score"]
                if "score" in result and "score" not in documents[chunk_id]:
                    documents[chunk_id]["score"] = result["score"]

            if "similarity_score" in result:
                documents[chunk_id]["dense_score"] = float(result["similarity_score"])
            if "score" in result:
                documents[chunk_id]["bm25_score"] = float(result["score"])

    # ---------------------------------------------------------
    # Rank by RRF score
    #
    # chunk_id provides deterministic ordering when two
    # documents have exactly the same RRF score.
    # ---------------------------------------------------------

    ranked_ids = sorted(
        scores.keys(),
        key=lambda chunk_id: (
            -scores[chunk_id],
            chunk_id,
        ),
    )

    # ---------------------------------------------------------
    # Build final results
    # ---------------------------------------------------------

    merged_results = []

    for final_rank, chunk_id in enumerate(
        ranked_ids[:top_k],
        start=1,
    ):
        result = dict(documents[chunk_id])

        result["rrf_score"] = scores[chunk_id]
        result["rank"] = final_rank

        merged_results.append(result)

    return merged_results


def weighted_score_fusion(
    dense_results: list[dict[str, Any]],
    sparse_results: list[dict[str, Any]],
    top_k: int = 10,
    alpha: float = 0.5,
) -> list[dict[str, Any]]:
    """
    Merge dense and sparse retrieval results using min-max normalized
    weighted score fusion:

        fused_score = alpha * norm_dense + (1 - alpha) * norm_sparse

    Parameters
    ----------
    dense_results:
        Ranked results from the dense retriever (using 'similarity_score').
    sparse_results:
        Ranked results from BM25 (using 'score').
    top_k:
        Maximum number of final results.
    alpha:
        Weight for dense similarity in [0.0, 1.0].
        alpha=1.0 -> pure dense; alpha=0.0 -> pure sparse.
    """
    if top_k <= 0:
        return []

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0.")

    def _normalize_scores(items: list[dict[str, Any]], key: str) -> dict[str, float]:
        if not items:
            return {}
        raw = {}
        for item in items:
            cid = item.get("chunk_id")
            if not cid:
                raise ValueError("Every retrieval result must contain 'chunk_id'.")
            raw[cid] = float(item.get(key, 0.0))
        min_s = min(raw.values())
        max_s = max(raw.values())
        if max_s == min_s:
            return {cid: (1.0 if val > 0 else 0.0) for cid, val in raw.items()}
        return {cid: (val - min_s) / (max_s - min_s) for cid, val in raw.items()}

    norm_dense = _normalize_scores(dense_results, "similarity_score")
    norm_sparse = _normalize_scores(sparse_results, "score")

    documents: dict[str, dict[str, Any]] = {}
    for item in dense_results:
        cid = item["chunk_id"]
        documents[cid] = dict(item)
        documents[cid]["dense_score"] = float(item.get("similarity_score", 0.0))
        documents[cid].setdefault("bm25_score", 0.0)

    for item in sparse_results:
        cid = item["chunk_id"]
        if cid not in documents:
            documents[cid] = dict(item)
            documents[cid].setdefault("dense_score", 0.0)
        documents[cid]["bm25_score"] = float(item.get("score", 0.0))

    fused_scores: dict[str, float] = {}
    for cid in documents:
        d_s = norm_dense.get(cid, 0.0)
        s_s = norm_sparse.get(cid, 0.0)
        fused_scores[cid] = alpha * d_s + (1.0 - alpha) * s_s

    ranked_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: (-fused_scores[cid], cid),
    )

    merged_results = []
    for final_rank, cid in enumerate(ranked_ids[:top_k], start=1):
        res = dict(documents[cid])
        res["fused_score"] = fused_scores[cid]
        res["rrf_score"] = fused_scores[cid]
        res["rank"] = final_rank
        merged_results.append(res)

    return merged_results