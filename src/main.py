import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.embeddings import Embedder
from src.vectorstore import VectorStore

def main():
    query_text = "What algorithms and multi-layer networks are used in deep learning?"
    top_k = 3

    print("=========================================")
    print("Day 4: ChromaDB Vector Database Search")
    print("=========================================")
    print()
    print(f"Query Text: \"{query_text}\"")
    print()

    try:
        # 1. Generate live query embedding
        embedder = Embedder()
        query_vector = embedder.embed_text(query_text)

        # 2. Connect to ChromaDB persistent collection
        store = VectorStore(collection_name="knowledge_chunks")

        # 3. Query ChromaDB using HNSW indexing
        results = store.search(query_vector, top_k=top_k)

        print(f"Top {len(results)} ChromaDB ANN Search Results:")
        print("-----------------------------------------")

        for idx, doc in enumerate(results, start=1):
            print(f"{idx}. {doc['title']} [Chunk ID: {doc['id']}]")
            print(f"   Similarity Score: {doc['similarity_score']:.4f}")
            print(f"   Passage: \"{doc['content']}\"")
            print()

    except Exception as e:
        print(f"Error executing ChromaDB search: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()