import json

from src.vectorstore import VectorStore


DATA_PATH = "data/chunked_documents.json"


def main():
    print("=" * 70)
    print("INDEXING REAL DATA INTO CHROMADB")
    print("=" * 70)

    # Load existing chunks
    with open(
        DATA_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        documents = json.load(file)

    print(
        f"Documents loaded: {len(documents)}"
    )

    # Verify vectors exist
    for document in documents:
        if "vector" not in document:
            raise ValueError(
                f"Missing vector for "
                f"{document['id']}"
            )

        if len(document["vector"]) != 384:
            raise ValueError(
                f"Invalid vector dimension for "
                f"{document['id']}: "
                f"{len(document['vector'])}"
            )

    # Connect to ChromaDB
    vector_store = VectorStore()

    print(
        f"Existing ChromaDB vectors: "
        f"{vector_store.get_count()}"
    )

    # Avoid duplicate insertion
    existing_ids = set()

    if vector_store.get_count() > 0:
        existing = vector_store.collection.get(
            include=[]
        )

        existing_ids = set(
            existing.get("ids", [])
        )

    documents_to_add = [
        document
        for document in documents
        if document["id"] not in existing_ids
    ]

    if not documents_to_add:
        print(
            "All documents are already indexed."
        )
    else:
        print(
            f"Adding {len(documents_to_add)} "
            f"documents to ChromaDB..."
        )

        vector_store.add_documents(
            documents_to_add
        )

    print(
        f"Final ChromaDB count: "
        f"{vector_store.get_count()}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()