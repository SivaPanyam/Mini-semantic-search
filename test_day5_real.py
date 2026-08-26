import json

from src.bm25 import BM25Document, BM25Retriever


# ---------------------------------------------------------
# Load the chunks produced by Days 1-3
# ---------------------------------------------------------

with open(
    "data/chunked_documents.json",
    "r",
    encoding="utf-8",
) as file:
    chunks = json.load(file)


# ---------------------------------------------------------
# Convert existing chunks into BM25 documents
# ---------------------------------------------------------

documents = [
    BM25Document(
        chunk_id=chunk["id"],
        text=chunk["content"],
        metadata={
            "parent_id": chunk["parent_id"],
            "title": chunk["title"],
            "chunk_index": chunk["chunk_index"],
            "word_count": chunk["word_count"],
        },
    )
    for chunk in chunks
]


# ---------------------------------------------------------
# Build BM25 index
# ---------------------------------------------------------

retriever = BM25Retriever(documents)

print()
print("=" * 60)
print("DAY 5 - BM25 REAL DATA TEST")
print("=" * 60)
print(f"Documents indexed: {len(retriever)}")
print("=" * 60)


# ---------------------------------------------------------
# Interactive search
# ---------------------------------------------------------

while True:

    query = input("\nEnter search query (or 'exit'): ")

    if query.lower().strip() == "exit":
        break

    results = retriever.search(
        query=query,
        top_k=5,
    )

    print()
    print("-" * 60)

    if not results:
        print("No results found.")
        continue

    for result in results:

        print(f"Rank:      {result['rank']}")
        print(f"Score:     {result['score']:.4f}")
        print(f"Chunk ID:  {result['chunk_id']}")
        print(f"Title:     {result['metadata']['title']}")
        print(f"Chunk:     {result['metadata']['chunk_index']}")
        print(f"Content:   {result['text']}")

        print("-" * 60)