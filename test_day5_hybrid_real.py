import json

from src.bm25 import BM25Document, BM25Retriever
from src.embeddings import Embedder
from src.hybrid_search import HybridRetriever
from src.vectorstore import VectorStore


DATA_PATH = "data/chunked_documents.json"


def load_bm25_documents() -> list[BM25Document]:
    """
    Load the existing chunks and convert them into
    BM25 documents.

    BM25 searches both the title and content.
    """

    with open(
        DATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    documents = []

    for chunk in chunks:
        searchable_text = (
            f"{chunk['title']} "
            f"{chunk['content']}"
        )

        documents.append(
            BM25Document(
                chunk_id=chunk["id"],
                text=searchable_text,
                metadata={
                    "parent_id": chunk["parent_id"],
                    "title": chunk["title"],
                    "chunk_index": chunk["chunk_index"],
                    "word_count": chunk["word_count"],
                },
            )
        )

    return documents


def print_results(
    results: list[dict],
) -> None:
    """
    Print hybrid retrieval results.
    """

    if not results:
        print("\nNo hybrid results found.")
        return

    print()

    for result in results:
        metadata = result.get("metadata", {})

        print("-" * 80)

        print(
            f"Rank:          {result['rank']}"
        )

        print(
            f"RRF Score:     "
            f"{result['rrf_score']:.6f}"
        )

        print(
            f"Chunk ID:      "
            f"{result['chunk_id']}"
        )

        print(
            f"Title:         "
            f"{metadata.get('title', '')}"
        )

        print(
            f"Content:       "
            f"{result['text']}"
        )

        if "similarity_score" in result:
            print(
                f"Dense Score:   "
                f"{result['similarity_score']:.4f}"
            )


def main() -> None:
    """
    Run real hybrid retrieval using:

        SentenceTransformer
                ↓
            ChromaDB
                +
              BM25
                ↓
               RRF
    """

    print()
    print("=" * 80)
    print("DAY 5 - REAL HYBRID RETRIEVAL TEST")
    print("=" * 80)

    # ---------------------------------------------------------
    # 1. Load BM25 documents
    # ---------------------------------------------------------

    print("\nLoading BM25 documents...")

    bm25_documents = load_bm25_documents()

    bm25 = BM25Retriever(
        bm25_documents
    )

    print(
        f"BM25 documents indexed: {len(bm25)}"
    )

    # ---------------------------------------------------------
    # 2. Initialize ChromaDB
    # ---------------------------------------------------------

    print("\nConnecting to ChromaDB...")

    vector_store = VectorStore()

    print(
        f"ChromaDB vectors: "
        f"{vector_store.get_count()}"
    )

    # ---------------------------------------------------------
    # 3. Load embedding model
    # ---------------------------------------------------------

    print("\nLoading embedding model...")

    embedder = Embedder()

    print(
        f"Embedding dimension: "
        f"{embedder.dimension}"
    )

    # ---------------------------------------------------------
    # 4. Create hybrid retriever
    # ---------------------------------------------------------

    hybrid = HybridRetriever(
        dense_retriever=vector_store,
        sparse_retriever=bm25,
    )

    print("\nHybrid retriever ready.")

    print("=" * 80)

    print(
        "\nTry queries such as:"
    )

    print("  machine learning")
    print("  neural network")
    print("  backpropagation")
    print("  back propogation")
    print("  computer vision")
    print("  tokenization")
    print("  AI")

    print("\nType 'exit' to quit.")

    # ---------------------------------------------------------
    # 5. Interactive retrieval
    # ---------------------------------------------------------

    while True:

        try:
            query = input(
                "\nEnter search query: "
            ).strip()

        except (
            KeyboardInterrupt,
            EOFError,
        ):
            print("\nExiting.")
            break

        if query.lower() == "exit":
            print("Exiting.")
            break

        if not query:
            print(
                "Please enter a search query."
            )
            continue

        print(
            "\nGenerating query embedding..."
        )

        query_vector = embedder.embed_text(
            query
        )

        # -----------------------------------------------------
        # Hybrid retrieval
        # -----------------------------------------------------

        results = hybrid.search(
            query_vector=query_vector,
            query=query,
            top_k=5,
        )

        # -----------------------------------------------------
        # Display results
        # -----------------------------------------------------

        print()
        print("=" * 80)
        print(
            f"QUERY: {query}"
        )
        print("=" * 80)

        print_results(results)


if __name__ == "__main__":
    main()