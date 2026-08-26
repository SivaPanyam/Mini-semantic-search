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
            # the document.
            if chunk_id not in documents:
                documents[chunk_id] = dict(result)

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