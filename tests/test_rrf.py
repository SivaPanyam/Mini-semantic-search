import pytest

from src.rrf import rrf_merge


def make_result(
    chunk_id: str,
    text: str = "",
):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {},
    }


@pytest.mark.unit
def test_rrf_combines_two_ranked_lists():
    dense = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
    ]

    bm25 = [
        make_result("B"),
        make_result("C"),
        make_result("D"),
    ]

    merged = rrf_merge(
        [dense, bm25],
        top_k=4,
    )

    ids = [
        item["chunk_id"]
        for item in merged
    ]

    assert set(ids) == {"A", "B", "C", "D"}
    assert ids[0] == "B"


@pytest.mark.unit
def test_rrf_duplicate_documents_are_merged():
    dense = [
        make_result("A"),
        make_result("B"),
    ]

    bm25 = [
        make_result("A"),
        make_result("C"),
    ]

    merged = rrf_merge(
        [dense, bm25],
        top_k=3,
    )

    ids = [
        item["chunk_id"]
        for item in merged
    ]

    assert len(ids) == 3
    assert ids.count("A") == 1


@pytest.mark.unit
def test_rrf_respects_top_k():
    dense = [
        make_result("A"),
        make_result("B"),
        make_result("C"),
        make_result("D"),
    ]

    merged = rrf_merge(
        [dense],
        top_k=2,
    )

    assert len(merged) == 2
    assert [
        item["chunk_id"]
        for item in merged
    ] == ["A", "B"]


@pytest.mark.unit
def test_rrf_score_is_present():
    merged = rrf_merge(
        [[make_result("A")]],
        top_k=1,
    )

    assert "rrf_score" in merged[0]
    assert merged[0]["rrf_score"] > 0


@pytest.mark.unit
def test_rrf_empty_lists():
    merged = rrf_merge(
        [[], []],
        top_k=5,
    )

    assert merged == []


@pytest.mark.unit
def test_rrf_top_rank_gets_higher_score():
    merged = rrf_merge(
        [[
            make_result("A"),
            make_result("B"),
        ]],
        top_k=2,
    )

    assert (
        merged[0]["rrf_score"]
        > merged[1]["rrf_score"]
    )


@pytest.mark.unit
def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError):
        rrf_merge(
            [[make_result("A")]],
            top_k=1,
            k=0,
        )


@pytest.mark.unit
def test_rrf_rejects_missing_chunk_id():
    bad_result = {
        "text": "No ID",
        "metadata": {},
    }

    with pytest.raises(ValueError):
        rrf_merge(
            [[bad_result]],
            top_k=1,
        )