from src.rrf import rrf_merge


def make_result(
    chunk_id: str,
    text: str,
):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": {},
    }


# ---------------------------------------------------------
# Simulated dense retrieval
# ---------------------------------------------------------

dense_results = [
    make_result(
        "doc_1_chunk_0",
        "Introduction to Neural Networks",
    ),
    make_result(
        "doc_2_chunk_0",
        "Deep Learning Fundamentals",
    ),
    make_result(
        "doc_5_chunk_0",
        "Computer Vision Overview",
    ),
]


# ---------------------------------------------------------
# Simulated BM25 retrieval
# ---------------------------------------------------------

bm25_results = [
    make_result(
        "doc_5_chunk_0",
        "Computer Vision Overview",
    ),
    make_result(
        "doc_2_chunk_0",
        "Deep Learning Fundamentals",
    ),
    make_result(
        "doc_3_chunk_0",
        "Machine Learning Algorithms",
    ),
]


# ---------------------------------------------------------
# RRF
# ---------------------------------------------------------

results = rrf_merge(
    [
        dense_results,
        bm25_results,
    ],
    top_k=5,
)


# ---------------------------------------------------------
# Display
# ---------------------------------------------------------

print()
print("=" * 60)
print("RRF TEST")
print("=" * 60)

for result in results:

    print(
        f"Rank: {result['rank']} | "
        f"Chunk: {result['chunk_id']} | "
        f"RRF Score: {result['rrf_score']:.6f}"
    )